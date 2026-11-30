"""Trainer boundary of the operator workflow: one factory, library-set seeds and epochs."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from ray import tune
from torch.utils.data import Dataset

from chem_operator.experiments import (
    ArtifactStore,
    EvaluationOutcome,
    ExperimentRunner,
    ExperimentSpec,
    OperatorExperiment,
    OperatorProblem,
    OperatorTrainer,
    RunContext,
    Tuner,
    TuningConfig,
    build_tuning_config,
    parse_operator_args,
    reader_split,
    run_context_from_namespace,
    run_operator,
    tuning_resources,
)
from chem_operator._experiments import operator_workflow
from chem_operator._experiments.tuning import _record_tuning_summary

DEFAULT_RESOURCES = {
    "cpus_per_trial": 1, "gpus_per_trial": None, "max_concurrent_trials": 1, "time_budget_s": None,
}


def spec(tmp_path: Path) -> ExperimentSpec:
    return ExperimentSpec(
        problem_id="synthetic",
        model_id="fno",
        benchmark_protocol_id="test-v1",
        dataset_fingerprints={"train": "a", "validation": "b", "test": "c"},
        fields=("temperature",),
        channels=("temperature",),
        units={"temperature": "K"},
        coordinates=("x", "y"),
        selected_test_case_ids=(0,),
        tuning_budget={"samples": 1, "epochs": 2},
        project_root=tmp_path,
    )


def problem(tmp_path: Path, *, ray_dir: Path | None = None, tune_epochs: int = 1,
            samples: int = 1) -> OperatorProblem:
    return OperatorProblem(
        problem_id="synthetic", fields=("temperature",), units={"temperature": "K"},
        coordinates=("x", "y"), protocol="test-v1", tune_epochs=tune_epochs, samples=samples,
        project_root=tmp_path, data_dir=tmp_path, runs_root=tmp_path / "runs",
        ray_dir=ray_dir or tmp_path / "ray", fingerprint=lambda data_dir, split: f"synthetic-{split}",
    )


def evaluate(trained, data, context):
    prediction = trained.predict(data, context).numpy()
    reference = np.stack([data[index]["y"].numpy() for index in range(len(data))])
    return EvaluationOutcome(
        metrics={"relative_l2": float(np.linalg.norm(prediction - reference) / np.linalg.norm(reference))},
        reconstructions={"case_ids": np.asarray((0,)), "reference": reference[:1],
                         "prediction": prediction[:1]},
        inference_seconds=0.1,
    )


def test_tuning_and_final_training_share_the_factory_with_stage_seed_and_epochs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A spy factory sees the context seed in every call, --tune-epochs in trials and 2x in final."""
    calls = tmp_path / "factory_calls.jsonl"

    # Local classes, so Ray pickles them by value: workers cannot import this test module.
    class TinyFields(Dataset):
        def __len__(self) -> int:
            return 4

        def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
            value = torch.full((1, 2, 2), float(index + 1))
            return {"x": value, "y": 2.0 * value}

    class Reader:
        def close(self) -> None:
            pass

    def trainer_factory(config, context):
        # Trials run in Ray workers, so record calls in a file rather than in memory.
        with calls.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({
                "trial": "trial_id" in context.provenance,
                "seed": config["seed"],
                "context_seed": context.seed,
                "epochs": config["epochs"],
            }) + "\n")
        return OperatorTrainer(lambda _config: torch.nn.Conv2d(1, 1, kernel_size=1),
                               {"batch_size": 2, "learning_rate": 1.0e-2, **config})

    # Ray's socket paths must stay short, so its temporary directory is not under tmp_path.
    synthetic = problem(tmp_path, ray_dir=Path("/tmp") / f"co-ray-{os.getpid()}-factory",
                        tune_epochs=5, samples=3)
    monkeypatch.setattr(sys, "argv", [
        "model.py", "--tune-seed", "7", "--tune-epochs", "2", "--samples", "1", "--plot-cases", "1",
        "--device", "cpu", "--runs-root", str(tmp_path / "runs"), "--run-id", "r",
    ])
    args = parse_operator_args(synthetic)
    context = run_operator(args, synthetic, OperatorExperiment(
        model_id="fno",
        open_split=lambda split, cache: reader_split(Reader, lambda reader: TinyFields(), cache=cache),
        make_trainer=trainer_factory,
        search_space={"learning_rate": tune.choice([1.0e-2])},
        evaluate=evaluate,
        tune_metric="best_valid_relative_l2",
    ))

    records = [json.loads(line) for line in calls.read_text(encoding="utf-8").splitlines()]
    trials = [record for record in records if record["trial"]]
    finals = [record for record in records if not record["trial"]]
    assert trials and finals
    assert all(record["seed"] == record["context_seed"] == 7 for record in records)
    assert {record["epochs"] for record in trials} == {2}
    assert {record["epochs"] for record in finals} == {4}

    store = ArtifactStore(context.paths.run_dir)
    manifest = store.read_manifest()
    assert manifest["status"] == "completed"
    assert manifest["provenance"]["final_epochs"] == 4
    assert manifest["provenance"]["final_epochs_source"] == "2x_tune"
    best = store.read_best_config()
    assert (best["seed"], best["epochs"]) == (7, 4)
    assert manifest["tuning_budget"]["tune_metric"] == "best_valid_relative_l2"
    assert manifest["training_metadata"]["checkpoint_metric"] == "relative_l2"
    assert manifest["tuning_budget"]["time_budget_s"] is None
    assert manifest["tuning_budget"]["completed_trials"] == 1
    assert manifest["provenance"]["tuning_resources"] == {
        "cpus_per_trial": 1, "gpus_per_trial": 0, "concurrent_trials": 1,
    }


@pytest.mark.parametrize("reserved", ("seed", "epochs"))
def test_tuner_rejects_search_spaces_that_set_seed_or_epochs(reserved: str) -> None:
    with pytest.raises(ValueError, match="must not define"):
        Tuner(lambda config: None, {"width": 4, reserved: 1})


def test_tuner_objectives_may_keep_their_own_keys() -> None:
    """Only trainer factories get the library's seed and epochs."""
    tuner = Tuner.from_objective(lambda *args: None, {"seed": 1, "epochs": 2})
    assert tuner.search_space == {"seed": 1, "epochs": 2}


def test_build_tuning_config_derives_gpus_from_the_device(tmp_path: Path) -> None:
    cpu = build_tuning_config(metric="best_valid_loss", samples=10, epochs=6, seed=3,
                              device=torch.device("cpu"), temp_dir=tmp_path)
    assert cpu.resources_per_trial == {"cpu": 1, "gpu": 0}  # one CPU per trial by default
    assert (cpu.ray_runtime.num_cpus, cpu.ray_runtime.num_gpus) == (1, 0)
    assert (cpu.metric, cpu.mode, cpu.num_samples, cpu.max_epochs, cpu.optuna_seed) == (
        "best_valid_loss", "min", 10, 6, 3)
    assert (cpu.optuna_startup_trials, cpu.reduction_factor, cpu.best_scope) == (2, 3, "last")
    assert cpu.ray_runtime.temp_dir == tmp_path.resolve()
    assert cpu.ray_runtime.object_store_memory == 100 * 1024**2

    cuda = build_tuning_config(metric="m", samples=1, epochs=1, seed=0, device="cuda")
    assert cuda.resources_per_trial == {"cpu": 1, "gpu": 1}
    assert "num_gpus" not in cuda.ray_runtime.init_kwargs()


def test_build_tuning_config_keeps_ray_totals_separate_from_trial_resources() -> None:
    shared = build_tuning_config(metric="m", samples=1, epochs=1, seed=0, device="cuda",
                                 cpus_per_trial=1.5, max_concurrent_trials=3)
    assert shared.resources_per_trial == {"cpu": 1.5, "gpu": 1}
    assert shared.ray_runtime.num_cpus == 5
    assert "num_gpus" not in shared.ray_runtime.init_kwargs()

    explicit = build_tuning_config(metric="m", samples=1, epochs=1, seed=0, device="cuda",
                                   gpus_per_trial=0.5, ray_cpus=16, ray_gpus=2,
                                   runtime_env={"working_dir": "."})
    assert explicit.resources_per_trial == {"cpu": 1, "gpu": 0.5}
    assert (explicit.ray_runtime.num_cpus, explicit.ray_runtime.num_gpus) == (16, 2)
    assert explicit.ray_runtime.runtime_env == {"working_dir": "."}


@pytest.mark.parametrize(("gpus_per_trial", "concurrency"), ((0.5, 1), (0.5, 3), (1, 2)))
def test_gpu_trial_demand_does_not_override_visible_node_capacity(
    gpus_per_trial, concurrency, monkeypatch,
) -> None:
    from ray._private import accelerators
    from ray._private.accelerators.nvidia_gpu import NvidiaGPUAcceleratorManager
    from ray._private.resource_and_label_spec import ResourceAndLabelSpec

    # Model a two-GPU host restricted to one GPU by its job allocation.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(accelerators, "get_all_accelerator_resource_names", lambda: {"GPU"})
    monkeypatch.setattr(accelerators, "get_accelerator_manager_for_resource",
                        lambda _: NvidiaGPUAcceleratorManager)
    monkeypatch.setattr(NvidiaGPUAcceleratorManager, "get_current_node_num_accelerators", lambda: 2)
    config = build_tuning_config(metric="m", samples=3, epochs=1, seed=0, device="cuda",
                                 gpus_per_trial=gpus_per_trial, max_concurrent_trials=concurrency)
    assert config.resources_per_trial["gpu"] == gpus_per_trial
    # Exercise Ray's hardware resolution, including its visibility cap, without
    # starting workers or requiring physical GPUs on the test host.
    _, node_gpus = ResourceAndLabelSpec._get_current_node_accelerator(
        config.ray_runtime.init_kwargs().get("num_gpus"), {})
    assert node_gpus == 1


def _operator_args(monkeypatch, tmp_path, *argv):
    synthetic = problem(tmp_path, samples=4)
    monkeypatch.setattr(sys, "argv", ["model.py", "--device", "cpu", "--runs-root",
                                      str(tmp_path / "runs"), "--run-id", "r", *argv])
    return synthetic, parse_operator_args(synthetic)


def test_resource_flags_default_to_one_cpu_and_no_limits(monkeypatch, tmp_path) -> None:
    _, args = _operator_args(monkeypatch, tmp_path)
    assert tuning_resources(args) == DEFAULT_RESOURCES

    _, args = _operator_args(monkeypatch, tmp_path, "--cpus-per-trial", "2", "--gpus-per-trial",
                             "0.5", "--concurrent-trials", "3", "--time-budget", "90")
    assert tuning_resources(args) == {
        "cpus_per_trial": 2.0, "gpus_per_trial": 0.5, "max_concurrent_trials": 3, "time_budget_s": 90.0,
    }


@pytest.mark.parametrize(("flag", "value"), (
    ("--cpus-per-trial", "0"), ("--cpus-per-trial", "-1"), ("--gpus-per-trial", "-0.5"),
    ("--concurrent-trials", "0"), ("--concurrent-trials", "1.5"), ("--time-budget", "0"),
))
def test_invalid_resource_flags_are_usage_errors(flag, value, monkeypatch, tmp_path, capsys) -> None:
    with pytest.raises(SystemExit) as error:
        _operator_args(monkeypatch, tmp_path, flag, value)
    assert error.value.code == 2
    assert flag in capsys.readouterr().err


def test_resource_help_explains_reproducibility_and_fractional_gpus(
    monkeypatch, tmp_path, capsys,
) -> None:
    with pytest.raises(SystemExit):
        _operator_args(monkeypatch, tmp_path, "--help")
    text = " ".join(capsys.readouterr().out.split())
    assert "not reproducible" in text
    assert "pass a fraction such as 0.5" in text
    assert "default: no limit" in text


def test_run_operator_passes_the_resource_flags_to_the_tuner(monkeypatch, tmp_path) -> None:
    class Captured(Exception):
        pass

    def fake_tuner(*args, config, **kwargs):
        raise Captured(config)

    class Reader:
        def close(self) -> None:
            pass

    monkeypatch.setattr(operator_workflow, "Tuner", fake_tuner)
    synthetic, args = _operator_args(monkeypatch, tmp_path, "--no-train", "--cpus-per-trial", "3",
                                 "--gpus-per-trial", "0.5", "--concurrent-trials", "2",
                                 "--time-budget", "90")
    with pytest.raises(Captured) as captured:
        run_operator(args, synthetic, OperatorExperiment(
            model_id="fno",
            open_split=lambda split, cache: reader_split(Reader, lambda reader: [0, 1, 2], cache=cache),
            make_trainer=lambda config, context: None, search_space={"width": 1},
            evaluate=lambda trainer, data, context: None, tune_metric="best_valid_data_loss",
        ))
    config = captured.value.args[0]
    assert config.metric == "best_valid_data_loss"
    assert config.resources_per_trial == {"cpu": 3.0, "gpu": 0.5}
    assert (config.max_concurrent_trials, config.time_budget_s) == (2, 90.0)
    assert config.ray_runtime.num_cpus == 6
    assert "num_gpus" not in config.ray_runtime.init_kwargs()

def test_run_provenance_records_resolved_tuning_resources(monkeypatch, tmp_path) -> None:
    _, args = _operator_args(monkeypatch, tmp_path)
    context = run_context_from_namespace(args, problem="p", model="m", seed=1)
    assert context.provenance["tuning_resources"] == {
        "cpus_per_trial": 1, "gpus_per_trial": 0, "concurrent_trials": 1,
    }
    _, args = _operator_args(monkeypatch, tmp_path, "--gpus-per-trial", "0.5",
                             "--concurrent-trials", "2", "--run-id", "r2")
    context = run_context_from_namespace(args, problem="p", model="m", seed=1)
    assert context.provenance["tuning_resources"] == {
        "cpus_per_trial": 1, "gpus_per_trial": 0.5, "concurrent_trials": 2,
    }


def test_tuning_records_its_time_budget_and_completed_trials(tmp_path: Path) -> None:
    """A fake tuning outcome: two trials finished, one errored, under a 60 s budget."""
    context = RunContext.create(tmp_path, problem="synthetic", model="fno", run_id="r", seed=1,
                                device="cpu")
    runner = ExperimentRunner(context, spec(tmp_path))
    runner.start()
    trials = [{"status": "completed"}, {"status": "error"}, {"status": "completed"}]
    _record_tuning_summary(runner.artifacts, TuningConfig(num_samples=5, time_budget_s=60.0),
                           trials, 12.5)
    manifest = runner.artifacts.read_manifest()
    assert manifest["tuning_budget"] == {
        "samples": 1, "epochs": 2, "tune_metric": "valid_relative_l2", "time_budget_s": 60.0,
        "completed_trials": 2,
    }
    assert manifest["timings"]["tuning_seconds"] == 12.5

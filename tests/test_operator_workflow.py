"""Trainer boundary of the operator workflow: one factory, library-set seeds and epochs."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from ray import tune
from torch.utils.data import Dataset

from chem_operator._experiments import Tuner, build_tuning_config
from chem_operator.experiments import (
    ArtifactStore,
    EvaluationOutcome,
    OperatorExperiment,
    OperatorProblem,
    OperatorTrainer,
    parse_operator_args,
    reader_split,
    run_operator,
)


def problem(tmp_path: Path, *, ray_dir: Path | None = None, tune_epochs: int = 1,
            samples: int = 1) -> OperatorProblem:
    return OperatorProblem(
        problem_id="synthetic", fields=("temperature",), units={"temperature": "K"},
        coordinates=("x", "y"), protocol="test-v1", tune_epochs=tune_epochs, samples=samples,
        project_root=tmp_path, data_dir=tmp_path, runs_root=tmp_path / "runs",
        ray_dir=ray_dir or tmp_path / "ray", fingerprint=lambda data_dir, split: f"synthetic-{split}",
    )


SCENARIOS = {
    # Library defaults: final training runs 2x --tune-epochs on one CPU per trial.
    "defaults": {
        "argv": ["--samples", "1"],
        "final_epochs": 4, "final_epochs_source": "2x_tune", "fail_first_trial": False,
        "tuning_resources": {"cpus_per_trial": 1, "gpus_per_trial": 0, "concurrent_trials": 1},
        "time_budget_s": None, "completed_trials": 1,
    },
    # Explicit epochs and resources; an errored trial is not counted as completed.
    "overrides": {
        "argv": ["--samples", "2", "--epochs", "3", "--cpus-per-trial", "2",
                 "--concurrent-trials", "2", "--time-budget", "600"],
        "final_epochs": 3, "final_epochs_source": "override", "fail_first_trial": True,
        "tuning_resources": {"cpus_per_trial": 2, "gpus_per_trial": 0, "concurrent_trials": 2},
        "time_budget_s": 600.0, "completed_trials": 1,
    },
}


@pytest.mark.parametrize("name", SCENARIOS)
def test_run_operator_tunes_and_trains_with_stage_seeds_epochs_and_resources(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A spy factory sees the context seed in every call, --tune-epochs in trials and the final
    epochs in final training; the manifest records the resolved epochs, resources and budget."""
    scenario = SCENARIOS[name]
    calls = tmp_path / "factory_calls.jsonl"
    failed_marker = tmp_path / "failed_trial"
    fail_first_trial = scenario["fail_first_trial"]

    # Local classes and functions, so Ray pickles them by value: workers cannot import this
    # test module.
    def evaluate(trained, data, context):
        prediction = trained.predict(data, context).numpy()
        reference = np.stack([data[index]["y"].numpy() for index in range(len(data))])
        return EvaluationOutcome(
            metrics={"relative_l2": float(np.linalg.norm(prediction - reference) / np.linalg.norm(reference))},
            reconstructions={"case_ids": np.asarray((0,)), "reference": reference[:1],
                             "prediction": prediction[:1]},
            inference_seconds=0.1,
        )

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
        trial_id = context.provenance.get("trial_id")
        # Trials run in Ray workers, so record calls in a file rather than in memory.
        with calls.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({
                "trial": trial_id is not None,
                "seed": config["seed"],
                "context_seed": context.seed,
                "epochs": config["epochs"],
            }) + "\n")
        if fail_first_trial and trial_id not in (None, "metric-check"):
            try:
                failed_marker.open("x").close()
            except FileExistsError:
                pass
            else:
                raise RuntimeError("the first tuning trial fails")
        return OperatorTrainer(lambda _config: torch.nn.Conv2d(1, 1, kernel_size=1),
                               {"batch_size": 2, "learning_rate": 1.0e-2, **config})

    # Ray's socket paths must stay short, so its temporary directory is not under tmp_path.
    synthetic = problem(tmp_path, ray_dir=Path("/tmp") / f"co-ray-{os.getpid()}-{name}",
                        tune_epochs=5, samples=3)
    monkeypatch.setattr(sys, "argv", [
        "model.py", "--tune-seed", "7", "--tune-epochs", "2", "--plot-cases", "1",
        "--device", "cpu", "--runs-root", str(tmp_path / "runs"), "--run-id", "r",
        *scenario["argv"],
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
    assert {record["epochs"] for record in finals} == {scenario["final_epochs"]}
    assert failed_marker.exists() is fail_first_trial

    store = ArtifactStore(context.paths.run_dir)
    store.validate_complete()
    manifest = store.read_manifest()
    assert manifest["status"] == "completed"
    assert manifest["provenance"]["final_epochs"] == scenario["final_epochs"]
    assert manifest["provenance"]["final_epochs_source"] == scenario["final_epochs_source"]
    best = store.read_best_config()
    assert (best["seed"], best["epochs"]) == (7, scenario["final_epochs"])
    assert manifest["tuning_budget"]["tune_metric"] == "best_valid_relative_l2"
    assert manifest["training_metadata"]["checkpoint_metric"] == "relative_l2"
    assert manifest["tuning_budget"]["time_budget_s"] == scenario["time_budget_s"]
    assert manifest["tuning_budget"]["completed_trials"] == scenario["completed_trials"]
    assert manifest["provenance"]["tuning_resources"] == scenario["tuning_resources"]


@pytest.mark.parametrize("reserved", ("seed", "epochs"))
def test_tuner_rejects_search_spaces_that_set_seed_or_epochs(reserved: str) -> None:
    with pytest.raises(ValueError, match="must not define"):
        Tuner(lambda config: None, {"width": 4, reserved: 1})


def test_build_tuning_config_sizes_ray_from_the_device_and_trial_resources() -> None:
    cpu = build_tuning_config(metric="m", samples=1, epochs=1, seed=0, device=torch.device("cpu"))
    assert cpu.resources_per_trial == {"cpu": 1, "gpu": 0}
    assert (cpu.ray_runtime.num_cpus, cpu.ray_runtime.num_gpus) == (1, 0)

    # Ray gets enough whole CPUs for every concurrent trial and detects the GPUs itself.
    shared = build_tuning_config(metric="m", samples=1, epochs=1, seed=0, device="cuda",
                                 cpus_per_trial=1.5, max_concurrent_trials=3)
    assert shared.resources_per_trial == {"cpu": 1.5, "gpu": 1}
    assert shared.ray_runtime.num_cpus == 5
    assert "num_gpus" not in shared.ray_runtime.init_kwargs()

    explicit = build_tuning_config(metric="m", samples=1, epochs=1, seed=0, device="cuda",
                                   gpus_per_trial=0.5, ray_cpus=16, ray_gpus=2)
    assert explicit.resources_per_trial == {"cpu": 1, "gpu": 0.5}
    assert (explicit.ray_runtime.num_cpus, explicit.ray_runtime.num_gpus) == (16, 2)


def _operator_args(monkeypatch, tmp_path, *argv):
    synthetic = problem(tmp_path, samples=4)
    monkeypatch.setattr(sys, "argv", ["model.py", "--device", "cpu", "--runs-root",
                                      str(tmp_path / "runs"), "--run-id", "r", *argv])
    return synthetic, parse_operator_args(synthetic)


@pytest.mark.parametrize(("flag", "value"), (
    ("--cpus-per-trial", "0"), ("--cpus-per-trial", "-1"), ("--gpus-per-trial", "-0.5"),
    ("--concurrent-trials", "0"), ("--concurrent-trials", "1.5"), ("--time-budget", "0"),
))
def test_invalid_resource_flags_are_usage_errors(flag, value, monkeypatch, tmp_path, capsys) -> None:
    with pytest.raises(SystemExit) as error:
        _operator_args(monkeypatch, tmp_path, flag, value)
    assert error.value.code == 2
    assert flag in capsys.readouterr().err

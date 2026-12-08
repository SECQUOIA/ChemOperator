"""Unit tests for structured run-manifest provenance fields (#52)."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from chem_operator.experiments import (
    EvaluationOutcome,
    ExperimentRunner,
    ExperimentSpec,
    MetricEvent,
    RunContext,
    TrainingOutcome,
    hardware_metadata,
)
from chem_operator._experiments import build_tuning_config, device as device_module
from chem_operator._experiments.workflow import (
    add_run_arguments,
    add_workflow_arguments,
    run_context_from_namespace,
    tuning_resources,
    tuning_resources_provenance,
)


def test_hardware_metadata_includes_system_ram_and_cpu_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    meta = hardware_metadata("cpu")
    assert isinstance(meta["total_ram_bytes"], int)
    assert meta["total_ram_bytes"] > 0
    assert isinstance(meta["available_ram_bytes"], int)
    assert 0 <= meta["available_ram_bytes"] <= meta["total_ram_bytes"]
    assert meta["logical_cpu_count"] is None or meta["logical_cpu_count"] > 0
    assert isinstance(meta["cpu_model"], str) and len(meta["cpu_model"]) > 0
    assert meta["processor"] == meta["cpu_model"]

    # Architecture-only or empty platform.processor() on Linux falls back to /proc/cpuinfo
    fake_cpuinfo = tmp_path / "cpuinfo"
    fake_cpuinfo.write_text(
        "processor\t: 0\nmodel name\t: AMD EPYC 7763 64-Core Processor\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(platform, "processor", lambda: "x86_64")
    orig_path = device_module.Path

    def _patched_path(p: str | Path) -> Path:
        return fake_cpuinfo if str(p) == "/proc/cpuinfo" else orig_path(p)

    monkeypatch.setattr(device_module, "Path", _patched_path)
    meta_linux = hardware_metadata("cpu")
    assert meta_linux["cpu_model"] == "AMD EPYC 7763 64-Core Processor"
    assert meta_linux["processor"] == "AMD EPYC 7763 64-Core Processor"
    assert meta_linux["device_name"] == "AMD EPYC 7763 64-Core Processor"

    # Empty processor + missing cpuinfo + empty machine falls back explicitly to "unavailable"
    missing_cpuinfo = tmp_path / "no_cpuinfo"
    monkeypatch.setattr(platform, "processor", lambda: "")
    monkeypatch.setattr(platform, "machine", lambda: "")
    monkeypatch.setattr(
        device_module,
        "Path",
        lambda p: missing_cpuinfo if str(p) == "/proc/cpuinfo" else orig_path(p),
    )
    meta_unavailable = hardware_metadata("cpu")
    assert meta_unavailable["cpu_model"] == "unavailable"
    assert meta_unavailable["device_name"] == "CPU"


def test_workflow_provenance_records_ram_time_budget_and_seeds(tmp_path: Path) -> None:
    parser = argparse.ArgumentParser()
    add_workflow_arguments(parser)
    add_run_arguments(parser, default_runs_root=tmp_path)
    parser.add_argument("--tune-epochs", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args(
        [
            "--device",
            "cpu",
            "--data-cache",
            "off",
            "--concurrent-trials",
            "2",
            "--time-budget",
            "120.5",
            "--seeds",
            "11",
            "22",
            "--tune-seed",
            "7",
        ]
    )
    args.cache_data = False
    args.data_cache_estimate_bytes = None

    tr_prov = tuning_resources_provenance(args, torch.device("cpu"))
    assert tr_prov == {
        "cpus_per_trial": 1,
        "gpus_per_trial": 0,
        "concurrent_trials": 2,
    }
    tuning_cfg = build_tuning_config(
        metric="best_valid_relative_l2",
        samples=4,
        epochs=5,
        seed=7,
        device=torch.device("cpu"),
        **tuning_resources(args),
    )
    assert tuning_cfg.time_budget_s == pytest.approx(120.5)

    ctx = run_context_from_namespace(
        args, problem="toy", model="fno", seed=42
    )
    assert ctx.seed == 7
    assert ctx.provenance["tune_seed"] == 7
    assert ctx.provenance["requested_seeds"] == [11, 22]
    assert ctx.provenance["data_loading"]["data_cache"] == "off"
    assert ctx.provenance["data_loading"]["cache_data"] is False
    assert ctx.provenance["tuning_resources"]["concurrent_trials"] == 2
    hw = hardware_metadata(ctx.device)
    assert hw["total_ram_bytes"] > 0


def test_runner_records_executed_epochs_and_refreshes_resumed_provenance(
    tmp_path: Path,
) -> None:
    spec = ExperimentSpec(
        problem_id="toy",
        model_id="fno",
        benchmark_protocol_id="toy-v1",
        dataset_fingerprints={"train": "a", "validation": "b", "test": "c"},
        fields=("u",),
        channels=("u",),
        units={"u": "-"},
        coordinates=("x",),
        selected_test_case_ids=(0,),
        tuning_budget={"samples": 1, "epochs": 2},
        project_root=tmp_path,
    )

    class _StubTrainer:
        def __init__(
            self,
            n_epochs: int,
            *,
            explicit_executed: int | None = None,
            sparse_step: int = 1,
        ) -> None:
            self.n_epochs = n_epochs
            self.explicit_executed = explicit_executed
            self.sparse_step = sparse_step

        def fit(self, train: Any, valid: Any, context: RunContext) -> TrainingOutcome:
            del train, valid
            ckpt = context.paths.checkpoint(".pt")
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"w": torch.tensor(1.0)}, ckpt)
            epochs = list(range(self.sparse_step, self.n_epochs + 1, self.sparse_step))
            history = tuple(
                MetricEvent(ep, "val", "relative_l2", 0.5 / ep) for ep in epochs
            )
            meta: dict[str, Any] = {"n_params": 12}
            if self.explicit_executed is not None:
                meta["executed_epochs"] = self.explicit_executed
            return TrainingOutcome(
                history=history,
                best_epoch=epochs[-1],
                timings={"final_training_seconds": 0.5},
                checkpoint=ckpt,
                metadata=meta,
            )

        def predict(self, data: Any, context: RunContext) -> torch.Tensor:
            del data, context
            return torch.zeros(1)

        def save_checkpoint(self, path: str | Path) -> Path:
            p = Path(path)
            p.write_bytes(b"x")
            return p

        def load_checkpoint(self, path: str | Path, context: RunContext) -> None:
            del path, context

        def resolved_config(self) -> dict[str, Any]:
            return {"epochs": 10}

        def reported_metrics(self) -> frozenset[str]:
            return frozenset({"best_valid_relative_l2"})

    def _eval(_trainer: Any, _test: Any, _ctx: RunContext) -> EvaluationOutcome:
        return EvaluationOutcome(
            metrics={"relative_l2": 0.1},
            reconstructions={"case_ids": np.array([0])},
            inference_seconds=0.01,
        )

    # 1. Flat run stopped early at 3 epochs out of configured 10
    flat_ctx = RunContext.create(
        tmp_path, problem="toy", model="fno", run_id="flat", seed=5, device="cpu"
    )
    flat_runner = ExperimentRunner(flat_ctx, spec)
    flat_runner.run(
        _StubTrainer(n_epochs=3),
        None,
        None,
        None,
        config={"epochs": 10},
        evaluator=_eval,
    )
    flat_manifest = json.loads(flat_ctx.paths.manifest.read_text(encoding="utf-8"))
    assert flat_manifest["training_metadata"]["executed_epochs"] == 3
    assert flat_manifest["training_metadata"]["best_epoch"] == 3
    assert flat_manifest["provenance"]["executed_epochs"] == 3
    assert flat_manifest["hardware"]["total_ram_bytes"] > 0

    # 2. Explicit trainer-provided executed_epochs overrides sparse history length
    sparse_ctx = RunContext.create(
        tmp_path, problem="toy", model="fno", run_id="sparse", seed=5, device="cpu"
    )
    ExperimentRunner(sparse_ctx, spec).run(
        _StubTrainer(n_epochs=20, explicit_executed=20, sparse_step=5),
        None,
        None,
        None,
        config={"epochs": 20},
        evaluator=_eval,
    )
    sparse_manifest = json.loads(sparse_ctx.paths.manifest.read_text(encoding="utf-8"))
    assert sparse_manifest["training_metadata"]["executed_epochs"] == 20
    assert sparse_manifest["provenance"]["executed_epochs"] == 20

    # 3. Two-stage CLI workflow (--no-train -> --no-tune --seeds ...) preserves
    # historical tuning provenance and does not pollute requested_seeds.
    parser = argparse.ArgumentParser()
    add_run_arguments(parser)
    add_workflow_arguments(parser)
    parser.add_argument("--tune-epochs", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=None)
    stage1_ns = parser.parse_args(
        [
            "--runs-root",
            str(tmp_path),
            "--run-id",
            "two_stage",
            "--device",
            "cpu",
            "--no-train",
            "--tune-seed",
            "7",
            "--concurrent-trials",
            "4",
            "--cpus-per-trial",
            "2",
            "--data-cache",
            "off",
        ]
    )
    stage1_ctx = run_context_from_namespace(
        stage1_ns, problem="toy", model="fno", seed=42
    )
    assert stage1_ctx.provenance["tune_seed"] == 7
    assert stage1_ctx.provenance["tuning_resources"]["concurrent_trials"] == 4
    assert stage1_ctx.provenance["tuning_resources"]["cpus_per_trial"] == 2
    assert "requested_seeds" not in stage1_ctx.provenance
    ExperimentRunner(stage1_ctx, spec).start()

    epochs_map = {10: 4, 20: 6, 30: 5}

    def _train_one(child_runner: ExperimentRunner, child_ctx: RunContext, cfg: dict[str, Any]):
        return child_runner.run(
            _StubTrainer(n_epochs=epochs_map[child_ctx.seed]),
            None,
            None,
            None,
            config=cfg,
            evaluator=_eval,
        )

    stage2_ns = parser.parse_args(
        [
            "--runs-root",
            str(tmp_path),
            "--run-id",
            "two_stage",
            "--device",
            "cpu",
            "--no-tune",
            "--seeds",
            "10",
            "20",
            "--data-cache",
            "on",
            "--num-workers",
            "2",
        ]
    )
    stage2_ctx = run_context_from_namespace(
        stage2_ns, problem="toy", model="fno", seed=42
    )
    assert "tune_seed" not in stage2_ctx.provenance
    assert "tuning_resources" not in stage2_ctx.provenance
    assert stage2_ctx.provenance["requested_seeds"] == [10, 20]
    ExperimentRunner(stage2_ctx, spec).run_seeds(
        (10, 20), _train_one, config={"epochs": 10}
    )

    # Extend with seed 30 using direct RunContext.create (including default tuning fields)
    # to verify preserve_tuning protects Stage 1 provenance even for programmatic callers.
    stage3_ctx = RunContext.create(
        tmp_path,
        problem="toy",
        model="fno",
        run_id="two_stage",
        seed=42,
        device="cpu",
        provenance={
            "tune_seed": 42,
            "tuning_resources": {"cpus_per_trial": 1, "gpus_per_trial": 0, "concurrent_trials": 1},
            "requested_seeds": [30],
            "data_loading": {"data_cache": "on", "cache_data": True, "num_workers": 2},
        },
    )
    ExperimentRunner(stage3_ctx, spec).run_seeds(
        (30,), _train_one, config={"epochs": 10}
    )
    parent_manifest = json.loads(stage3_ctx.paths.manifest.read_text(encoding="utf-8"))
    assert parent_manifest["seeds"] == [10, 20, 30]
    assert parent_manifest["tuning_seed"] == 7
    assert parent_manifest["provenance"]["tune_seed"] == 7
    assert parent_manifest["provenance"]["tuning_resources"]["concurrent_trials"] == 4
    assert parent_manifest["provenance"]["tuning_resources"]["cpus_per_trial"] == 2
    assert parent_manifest["provenance"]["executed_epochs_by_seed"] == {
        "10": 4,
        "20": 6,
        "30": 5,
    }
    assert parent_manifest["provenance"]["requested_seeds"] == [10, 20, 30]
    assert parent_manifest["provenance"]["data_loading"]["cache_data"] is True
    assert parent_manifest["provenance"]["tuning_data_loading"]["data_cache"] == "off"

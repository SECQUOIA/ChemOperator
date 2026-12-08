"""Unit tests for structured run-manifest provenance fields (#52)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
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
from chem_operator._experiments.workflow import (
    add_run_arguments,
    add_workflow_arguments,
    run_context_from_namespace,
    tuning_resources_provenance,
)


def test_hardware_metadata_includes_system_ram() -> None:
    meta = hardware_metadata("cpu")
    assert isinstance(meta["total_ram_bytes"], int)
    assert meta["total_ram_bytes"] > 0
    assert isinstance(meta["available_ram_bytes"], int)
    assert 0 <= meta["available_ram_bytes"] <= meta["total_ram_bytes"]
    assert meta["logical_cpu_count"] is None or meta["logical_cpu_count"] > 0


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

    ctx = run_context_from_namespace(
        args, problem="toy", model="fno", seed=42
    )
    assert ctx.seed == 7
    assert ctx.provenance["tune_seed"] == 7
    assert ctx.provenance["requested_seeds"] == [11, 22]
    assert ctx.provenance["data_loading"]["data_cache"] == "off"
    assert ctx.provenance["data_loading"]["cache_data"] is False
    assert ctx.provenance["tuning_resources"]["concurrent_trials"] == 2


def test_runner_records_executed_epochs_for_flat_and_multiseed_runs(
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
        def __init__(self, n_epochs: int) -> None:
            self.n_epochs = n_epochs

        def fit(self, train: Any, valid: Any, context: RunContext) -> TrainingOutcome:
            del train, valid
            ckpt = context.paths.checkpoint(".pt")
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"w": torch.tensor(1.0)}, ckpt)
            history = tuple(
                MetricEvent(ep, "val", "relative_l2", 0.5 / ep)
                for ep in range(1, self.n_epochs + 1)
            )
            return TrainingOutcome(
                history=history,
                best_epoch=self.n_epochs,
                timings={"final_training_seconds": 0.5},
                checkpoint=ckpt,
                metadata={"n_params": 12},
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

    # 2. Multi-seed run with distinct early-stopping counts per seed
    ms_ctx = RunContext.create(
        tmp_path, problem="toy", model="fno", run_id="multiseed", seed=1, device="cpu"
    )
    ms_runner = ExperimentRunner(ms_ctx, spec)
    epochs_map = {10: 4, 20: 6}

    def _train_one(child_runner: ExperimentRunner, child_ctx: RunContext, cfg: dict[str, Any]):
        return child_runner.run(
            _StubTrainer(n_epochs=epochs_map[child_ctx.seed]),
            None,
            None,
            None,
            config=cfg,
            evaluator=_eval,
        )

    ms_runner.run_seeds((10, 20), _train_one, config={"epochs": 10})
    parent_manifest = json.loads(ms_ctx.paths.manifest.read_text(encoding="utf-8"))
    assert parent_manifest["seeds"] == [10, 20]
    assert parent_manifest["provenance"]["executed_epochs_by_seed"] == {"10": 4, "20": 6}

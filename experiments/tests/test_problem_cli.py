"""Every problem's model and plot scripts follow the library's CLI contracts."""

from __future__ import annotations

import importlib
import subprocess
import sys

import pytest

from chem_operator.experiments import final_epochs, parse_operator_args
from experiments.paths import project_root

# The resource flags as parsed: 1 CPU per trial, GPUs from the device, 1 trial, no time limit.
DEFAULT_RESOURCES = {
    "cpus_per_trial": 1, "gpus_per_trial": None, "concurrent_trials": 1, "time_budget": None,
}


@pytest.mark.parametrize("problem", ("cstr", "packed_bed_1d", "pfr", "pipe_flow"))
def test_1d_parsers_use_the_standard_operator_cli(problem, monkeypatch, tmp_path) -> None:
    common = importlib.import_module(f"experiments.{problem}.common")
    monkeypatch.setattr(sys, "argv", ["model.py"])
    args = parse_operator_args(common.PROBLEM)
    assert args.data_dir == common.PROBLEM.data_dir
    assert (args.epochs, args.max_cases) == (None, None)
    assert (args.tune_epochs, args.samples) == (common.MAX_EPOCHS, common.NUM_SAMPLES)
    assert args.plot_cases == 2
    assert final_epochs(args) == 2 * common.MAX_EPOCHS

    monkeypatch.setattr(sys, "argv", [
        "model.py", "--data-dir", str(tmp_path), "--epochs", "3", "--tune-epochs", "2",
        "--samples", "4", "--max-cases", "5", "--plot-cases", "1",
    ])
    args = parse_operator_args(common.PROBLEM)
    assert (args.data_dir, args.epochs, args.tune_epochs, args.samples, args.max_cases,
            args.plot_cases) == (tmp_path, 3, 2, 4, 5, 1)
    assert final_epochs(args) == 3
    # run_operator resolves --data-cache later, from the experiment's splits.
    assert not hasattr(args, "cache_data")


@pytest.mark.parametrize(
    "problem", ("cstr", "pfr", "packed_bed_1d", "pipe_flow", "pfr_heat", "pipe_flow_transient", "q2d"),
)
def test_every_script_inherits_the_resource_defaults(problem, monkeypatch) -> None:
    common = importlib.import_module(f"experiments.{problem}.common")
    monkeypatch.setattr(sys, "argv", ["model.py"])
    args = parse_operator_args(common.PROBLEM)
    assert {name: getattr(args, name) for name in DEFAULT_RESOURCES} == DEFAULT_RESOURCES


@pytest.mark.parametrize(
    "script",
    (
        "experiments.cstr.plot",
        "experiments.packed_bed_1d.plot",
        "experiments.pfr.plot",
        "experiments.pfr_heat.plot",
        "experiments.pipe_flow.plot",
        "experiments.pipe_flow_transient.plot",
        "experiments.q2d.plot",
        "experiments.cstr.plot",
    ),
)
def test_plot_scripts_require_run_paths(script: str) -> None:
    command = [sys.executable, "-m", script]
    help_result = subprocess.run(
        [*command, "--help"], cwd=project_root(), capture_output=True, text=True,
        check=False,
    )
    assert help_result.returncode == 0, help_result.stderr
    assert "--run RUN" in help_result.stdout
    assert "--recent" in help_result.stdout
    assert "--runs-root RUNS_ROOT" in help_result.stdout
    assert "--output-dir OUTPUT_DIR" in help_result.stdout
    assert "--cases CASES" in help_result.stdout
    assert "--deeponet-run" not in help_result.stdout

    missing_result = subprocess.run(
        command, cwd=project_root(), capture_output=True, text=True, check=False,
    )
    assert missing_result.returncode != 0
    assert "--run" in missing_result.stderr

"""Every problem's OperatorProblem reproduces the specs and CLI defaults its scripts had before it.

The expected values were recorded from the scripts at commit 2487c37, when each
problem still built its spec by hand. Fingerprints are checked on dummy split
files with fixed bytes, so they do not depend on the real datasets. Every model
script is also run on generated HDF5 splits, with run_operator replaced, to
check the experiments it passes.
"""

from __future__ import annotations

import importlib
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from chem_operator.experiments import fingerprint_path, operator_spec, parse_operator_args
from experiments.paths import project_root

PROBLEMS = {
    "cstr": dict(
        problem_id="cstr_non_isothermal", protocol="operator-cartesian-logtime-v1",
        fields=["T", "P", "X"], channels=["T", "P", "X"], units={"T": "K", "P": "Pa", "X": "-"},
        coordinates=["t"], data_dir="datasets/cstr", tune_epochs=40, samples=15,
    ),
    "pfr": dict(
        problem_id="pfr_chain", protocol="operator-cartesian-v1",
        fields=["T", "P", "X", "velocity"], channels=["T", "P", "X", "velocity"],
        units={"T": "K", "P": "Pa", "X": "-", "velocity": "m/s"},
        coordinates=["z"], data_dir="datasets/pfr", tune_epochs=40, samples=15,
    ),
    "packed_bed_1d": dict(
        problem_id="packed_bed_1d", protocol="operator-cartesian-v1",
        fields=["T", "P", "X", "Z", "rhou", "velocity"], channels=["T", "P", "X", "Z", "rhou", "velocity"],
        units={"T": "K", "P": "Pa", "X": "-", "Z": "-", "rhou": "kg/(m2 s)", "velocity": "m/s"},
        coordinates=["z"], data_dir="datasets/packed_bed_1D", tune_epochs=30, samples=15,
    ),
    "pipe_flow": dict(
        problem_id="pipe_flow", protocol="operator-cartesian-v1",
        fields=["velocity"], channels=["velocity"], units={"velocity": "m/s"},
        coordinates=["r"], data_dir="datasets/pipe_flow", tune_epochs=20, samples=15,
    ),
    "pfr_heat": dict(
        problem_id="pfr_heat", protocol="operator-cartesian-v1",
        fields=["F_A", "F_B", "F_C", "T_gas", "T_solid"],
        channels={"pfr": ["F_A", "F_B", "F_C", "T_gas"], "wall": ["T_solid"]},
        units={"F_A": "mol/s", "F_B": "mol/s", "F_C": "mol/s", "T_gas": "K", "T_solid": "K"},
        coordinates={"pfr": ["z"], "wall": ["z", "r"]},
        data_dir="datasets/pfr_heat", tune_epochs=60, samples=15,
    ),
    "pipe_flow_transient": dict(
        problem_id="pipe_flow_transient", protocol="operator-cartesian-v1",
        fields=["velocity"], channels=["velocity"], units={"velocity": "m/s"},
        coordinates=["t", "r"], data_dir="datasets/pipe_flow_transient", tune_epochs=10, samples=15,
    ),
    "q2d": dict(
        problem_id="q2d_cmr", protocol="operator-cartesian-v1",
        fields=["X_CH4", "X_H2", "theta_C(s)"], channels=["X_CH4", "X_H2", "theta_C(s)"],
        units={"X_CH4": "-", "X_H2": "-", "theta_C(s)": "-"},
        coordinates=["z", "r"], data_dir="datasets/q2d_cmr", tune_epochs=30, samples=15,
    ),
}

ROLLOUT = "rollout-one-step-v1"

# Script -> (model IDs, benchmark protocol of its runs).
SCRIPTS = {
    "cstr/deeponet": (("deeponet",), "operator-cartesian-logtime-v1"),
    "cstr/pod_deeponet": (("pod_deeponet",), "operator-cartesian-logtime-v1"),
    "cstr/fno": (("fno",), "operator-cartesian-logtime-v1"),
    "pfr/deeponet": (("deeponet",), "operator-cartesian-v1"),
    "pfr/pod_deeponet": (("pod_deeponet",), "operator-cartesian-v1"),
    "pfr/fno": (("fno",), "operator-cartesian-v1"),
    "packed_bed_1d/deeponet": (("deeponet",), "operator-cartesian-v1"),
    "packed_bed_1d/pod_deeponet": (("pod_deeponet",), "operator-cartesian-v1"),
    "packed_bed_1d/fno": (("fno",), "operator-cartesian-v1"),
    "pipe_flow/deeponet": (("deeponet",), "operator-cartesian-v1"),
    "pipe_flow/pod_deeponet": (("pod_deeponet",), "operator-cartesian-v1"),
    "pipe_flow/fno": (("fno_data", "fno_physics"), "operator-cartesian-v1"),
    "pipe_flow/physics_deeponet": (("physics_deeponet_data", "physics_deeponet_physics"), "operator-cartesian-v1"),
    "pfr_heat/fno": (("fno_data", "fno_physics"), "operator-cartesian-v1"),
    "pfr_heat/deeponet_fno": (("deeponet_fno_data", "deeponet_fno_physics"), "operator-cartesian-v1"),
    "pfr_heat/pod_deeponet_fno": (("pod_deeponet_fno_data", "pod_deeponet_fno_physics"), "operator-cartesian-v1"),
    "pipe_flow_transient/field_fno": (("transient_fno",), "operator-cartesian-v1"),
    "pipe_flow_transient/field_nemo_fno": (("transient_nemo_fno_data", "transient_nemo_fno_physics"),
                                           "operator-cartesian-v1"),
    "pipe_flow_transient/rollout_deeponet": (("deeponet",), ROLLOUT),
    "pipe_flow_transient/rollout_fno": (("rollout_fno",), ROLLOUT),
    "pipe_flow_transient/rollout_nemo_deeponet": (("nemo_deeponet_data", "nemo_deeponet_physics"), ROLLOUT),
    "pipe_flow_transient/rollout_pod_deeponet": (("pod_deeponet",), ROLLOUT),
    "q2d/deeponet": (("deeponet",), "operator-cartesian-v1"),
    "q2d/pod_deeponet": (("pod_deeponet",), "operator-cartesian-v1"),
    "q2d/fno": (("fno",), "operator-cartesian-v1"),
    "q2d/tfno": (("tfno",), "operator-cartesian-v1"),
    "q2d/uno": (("uno",), "operator-cartesian-v1"),
}

# cstr fingerprints hash the raw-file fingerprint together with its log-time
# resampling settings. Recorded for split files holding b"cstr-<split>".
CSTR_FINGERPRINTS = {
    "train": "90e72f77fc13684de8c342cb2c3a63127c0893d33ce25f051570e56be8fc58d5",
    "validation": "af2688a8fa3bfc9ce01ade4a29edbdc452ebfc2975431f39b8b61922d39c9da7",
    "test": "b1750bdbf5d44f97baa2a3a85840f55349535a98975e35d116c84452070b40df",
}


def common(problem: str):
    return importlib.import_module(f"experiments.{problem}.common")


def as_plain(value):
    if isinstance(value, dict):
        return {key: list(item) for key, item in value.items()}
    return list(value)


def dummy_splits(tmp_path: Path, problem: str) -> Path:
    data_dir = tmp_path / problem
    data_dir.mkdir()
    for split in ("train", "valid", "test"):
        (data_dir / f"{PROBLEMS[problem]['problem_id']}_{split}.h5").write_bytes(f"{problem}-{split}".encode())
    return data_dir


@pytest.mark.parametrize("problem", PROBLEMS)
def test_problem_metadata_and_paths(problem: str) -> None:
    expected = PROBLEMS[problem]
    described = common(problem).PROBLEM
    assert (described.problem_id, described.protocol) == (expected["problem_id"], expected["protocol"])
    assert list(described.fields) == expected["fields"]
    assert as_plain(described.channels) == expected["channels"]
    assert described.units == expected["units"]
    assert as_plain(described.coordinates) == expected["coordinates"]
    assert (described.tune_epochs, described.samples) == (expected["tune_epochs"], expected["samples"])
    root = project_root()
    assert described.project_root == root
    assert described.data_dir == root / expected["data_dir"]
    assert described.runs_root == root / "artifacts" / "runs"
    assert described.ray_dir == root / ".ray"


@pytest.mark.parametrize("problem", PROBLEMS)
def test_problem_fingerprints(problem: str, tmp_path: Path) -> None:
    data_dir = dummy_splits(tmp_path, problem)
    fingerprints = common(problem).PROBLEM.dataset_fingerprints(data_dir)
    if problem == "cstr":
        assert fingerprints == CSTR_FINGERPRINTS
    else:
        stem = PROBLEMS[problem]["problem_id"]
        assert fingerprints == {
            name: fingerprint_path(data_dir / f"{stem}_{split}.h5")
            for name, split in (("train", "train"), ("validation", "valid"), ("test", "test"))
        }


class Parsed(Exception):
    """Stops a script's main() right after it has parsed its arguments."""


def parse_script_args(module, monkeypatch):
    """Run ``module.main()`` up to its parse; return the args and the parser call."""
    calls = []

    def parse(problem, **options):
        calls.append((problem, dict(options)))
        raise Parsed(parse_operator_args(problem, **options))

    monkeypatch.setattr(module, "parse_operator_args", parse)
    monkeypatch.setattr(sys, "argv", ["model.py"])
    with pytest.raises(Parsed) as parsed:
        module.main()
    (problem, options), = calls
    return parsed.value.args[0], problem, options


@pytest.mark.parametrize("name", SCRIPTS)
def test_script_specs_and_parser_defaults(name: str, tmp_path: Path, monkeypatch) -> None:
    problem, script = name.split("/")
    model_ids, protocol = SCRIPTS[name]
    module = importlib.import_module(f"experiments.{problem}.{script}")
    ids = getattr(module, "MODEL_IDS", None)
    assert (tuple(ids.values()) if ids else (module.MODEL_ID,)) == model_ids

    # Each script parses with its own problem and docstring, and only the
    # data/physics scripts add --variant.
    args, parsed_problem, options = parse_script_args(module, monkeypatch)
    assert parsed_problem is common(problem).PROBLEM
    if name == "q2d/fno":
        assert options.pop("parser").description == module.__doc__
        assert args.benchmark is True
    else:
        assert options.pop("description") == module.__doc__
    assert options == ({"variants": True} if ids else {})
    if ids:
        assert args.variants == ("data", "physics")
    expected = PROBLEMS[problem]
    root = project_root()
    assert (args.data_dir, args.runs_root) == (root / expected["data_dir"], root / "artifacts" / "runs")
    assert (args.tune_epochs, args.samples, args.epochs) == (expected["tune_epochs"], expected["samples"], None)
    assert (args.plot_cases, args.max_cases) == (2, None)

    described = common(problem).PROBLEM
    data_dir = dummy_splits(tmp_path, problem)
    override = common(problem).ROLLOUT_PROTOCOL if script.startswith("rollout_") else None
    for model_id in model_ids:
        for max_cases, selected in ((2, (0, 1)), (None, (0, 1, 2))):
            spec_args = SimpleNamespace(data_dir=data_dir, plot_cases=3, max_cases=max_cases,
                                        samples=4, tune_epochs=5)
            spec = operator_spec(spec_args, described, model_id, protocol=override)
            assert (spec.problem_id, spec.model_id) == (expected["problem_id"], model_id)
            assert spec.benchmark_protocol_id == protocol
            assert spec.dataset_fingerprints == described.dataset_fingerprints(data_dir)
            assert list(spec.fields) == expected["fields"]
            assert spec.selected_test_case_ids == selected
            assert spec.tuning_budget == {"samples": 4, "epochs": 5}
            assert spec.project_root == root


@pytest.mark.parametrize("name", SCRIPTS)
def test_scripts_pass_their_experiments_to_run_operator(name: str, monkeypatch, operator_data_dir) -> None:
    problem, script = name.split("/")
    module = importlib.import_module(f"experiments.{problem}.{script}")
    passed = []
    for target in (module, common(problem)):
        monkeypatch.setattr(target, "run_operator",
                            lambda args, described, experiment, **options: passed.append((described, experiment)),
                            raising=False)
    data_dir = operator_data_dir(problem)
    monkeypatch.setattr(sys, "argv", ["model.py", "--data-dir", str(data_dir), "--max-cases", "2",
                                      "--device", "cpu"])
    module.main()

    model_ids, protocol = SCRIPTS[name]
    assert tuple(experiment.model_id for _, experiment in passed) == model_ids
    for described, experiment in passed:
        assert described is common(problem).PROBLEM
        assert (experiment.protocol or described.protocol) == protocol
        assert experiment.tune_metric.startswith("best_valid_")
        assert not {"seed", "epochs"} & set(experiment.search_space)

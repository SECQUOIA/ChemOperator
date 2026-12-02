"""OperatorProblem: what every model on one problem shares, and the spec and CLI built from it."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from chem_operator.experiments import (
    OperatorProblem,
    fingerprint_path,
    operator_ray_runtime,
    operator_spec,
    parse_operator_args,
)


def problem(tmp_path: Path, **overrides) -> OperatorProblem:
    fields = dict(
        problem_id="synthetic", fields=("u", "T"), units={"u": "m/s", "T": "K"},
        coordinates=("x",), protocol="test-v1", tune_epochs=3, samples=4,
        project_root=tmp_path, data_dir=tmp_path / "data", runs_root=tmp_path / "runs",
        ray_dir=tmp_path / "ray",
    )
    return OperatorProblem(**(fields | overrides))


def write_splits(directory: Path, stem: str = "synthetic") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid", "test"):
        (directory / f"{stem}_{split}.h5").write_bytes(split.encode())


def spec_args(data_dir: Path, *, plot_cases: int = 3, max_cases: int | None = None):
    return SimpleNamespace(data_dir=data_dir, plot_cases=plot_cases, max_cases=max_cases,
                           samples=5, tune_epochs=2)


def test_channels_default_to_fields_and_paths_become_paths(tmp_path: Path) -> None:
    synthetic = problem(tmp_path, data_dir=str(tmp_path / "data"))
    assert synthetic.fields == ("u", "T")
    assert synthetic.channels == ("u", "T")
    assert synthetic.data_dir == tmp_path / "data"
    grouped = problem(tmp_path, channels={"a": ["u"], "b": ["T"]})
    assert grouped.channels == {"a": ["u"], "b": ["T"]}


def test_default_fingerprint_is_the_raw_split_file(tmp_path: Path) -> None:
    data_dir = tmp_path / "elsewhere"
    write_splits(data_dir)
    assert problem(tmp_path).dataset_fingerprints(data_dir) == {
        "train": fingerprint_path(data_dir / "synthetic_train.h5"),
        "validation": fingerprint_path(data_dir / "synthetic_valid.h5"),
        "test": fingerprint_path(data_dir / "synthetic_test.h5"),
    }


def test_a_custom_fingerprint_function_replaces_the_default(tmp_path: Path) -> None:
    calls = []

    def fingerprint(data_dir: Path, split: str) -> str:
        calls.append((data_dir, split))
        return f"custom:{split}"

    fingerprints = problem(tmp_path, fingerprint=fingerprint).dataset_fingerprints(tmp_path / "d")
    assert fingerprints == {"train": "custom:train", "validation": "custom:valid", "test": "custom:test"}
    assert calls == [(tmp_path / "d", "train"), (tmp_path / "d", "valid"), (tmp_path / "d", "test")]


@pytest.mark.parametrize(
    ("overrides", "message"),
    (
        ({"problem_id": " "}, "problem_id"),
        ({"protocol": ""}, "protocol"),
        ({"fields": ()}, "fields"),
        ({"tune_epochs": 0}, "tune_epochs"),
        ({"samples": 1.5}, "samples"),
        ({"samples": True}, "samples"),
    ),
)
def test_invalid_problems_are_rejected(tmp_path: Path, overrides, message) -> None:
    with pytest.raises(ValueError, match=message):
        problem(tmp_path, **overrides)


def test_operator_spec_takes_metadata_from_the_problem(tmp_path: Path) -> None:
    data_dir = tmp_path / "selected"
    write_splits(data_dir)
    synthetic = problem(tmp_path, coordinates={"a": ["x"]}, channels={"a": ["u", "T"]})

    spec = operator_spec(spec_args(data_dir, max_cases=2), synthetic, "fno")

    assert (spec.problem_id, spec.model_id, spec.benchmark_protocol_id) == ("synthetic", "fno", "test-v1")
    assert spec.dataset_fingerprints == synthetic.dataset_fingerprints(data_dir)
    assert spec.fields == ("u", "T")
    assert spec.channels == {"a": ["u", "T"]}
    assert spec.units == {"u": "m/s", "T": "K"}
    assert spec.coordinates == {"a": ["x"]}
    assert spec.selected_test_case_ids == (0, 1)
    assert spec.tuning_budget == {"samples": 5, "epochs": 2}
    assert spec.project_root == tmp_path
    assert operator_spec(spec_args(data_dir), synthetic, "fno").selected_test_case_ids == (0, 1, 2)


def test_operator_spec_protocol_override(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    write_splits(data_dir)
    spec = operator_spec(spec_args(data_dir), problem(tmp_path), "rollout", protocol="rollout-v1")
    assert spec.benchmark_protocol_id == "rollout-v1"
    with pytest.raises(ValueError, match="benchmark_protocol_id"):
        operator_spec(spec_args(data_dir), problem(tmp_path), "rollout", protocol="")


def test_parse_operator_args_reads_the_problem_defaults(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["model.py"])
    args = parse_operator_args(problem(tmp_path))
    assert (args.data_dir, args.runs_root) == (tmp_path / "data", tmp_path / "runs")
    assert (args.tune_epochs, args.samples, args.epochs) == (3, 4, None)

    monkeypatch.setattr(sys, "argv", ["model.py", "--data-dir", str(tmp_path / "other"),
                                      "--tune-epochs", "7", "--samples", "2"])
    args = parse_operator_args(problem(tmp_path))
    assert (args.data_dir, args.tune_epochs, args.samples) == (tmp_path / "other", 7, 2)


@pytest.mark.parametrize(
    ("argv", "variant", "variants"),
    (([], "both", ("data", "physics")),
     (["--variant", "both"], "both", ("data", "physics")),
     (["--variant", "data"], "data", ("data",)),
     (["--variant", "physics"], "physics", ("physics",))),
)
def test_parse_operator_args_resolves_the_variants(
    argv, variant, variants, tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.setattr(sys, "argv", ["model.py", *argv])
    args = parse_operator_args(problem(tmp_path), variants=True)
    assert (args.variant, args.variants) == (variant, variants)


def test_parse_operator_args_rejects_an_unknown_variant(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["model.py", "--variant", "invalid"])
    with pytest.raises(SystemExit) as error:
        parse_operator_args(problem(tmp_path), variants=True)
    assert error.value.code == 2
    assert "invalid choice: 'invalid'" in capsys.readouterr().err


def test_parse_operator_args_has_no_variant_flag_by_default(
    tmp_path: Path, monkeypatch, capsys,
) -> None:
    monkeypatch.setattr(sys, "argv", ["model.py"])
    args = parse_operator_args(problem(tmp_path))
    assert not hasattr(args, "variant") and not hasattr(args, "variants")
    monkeypatch.setattr(sys, "argv", ["model.py", "--variant", "data"])
    with pytest.raises(SystemExit) as error:
        parse_operator_args(problem(tmp_path))
    assert error.value.code == 2
    assert "unrecognized arguments: --variant data" in capsys.readouterr().err


def test_operator_ray_runtime_uses_the_given_directory(tmp_path: Path) -> None:
    runtime = operator_ray_runtime(tmp_path / "ray", cpus=2, gpus=0)
    assert runtime.temp_dir == (tmp_path / "ray").resolve()
    assert (runtime.num_cpus, runtime.num_gpus, runtime.runtime_env) == (2, 0, None)

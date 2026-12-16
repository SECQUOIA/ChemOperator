"""Data-loading defaults: cache casting, size estimates, and CLI resolution."""

from __future__ import annotations

import argparse
import json
import pickle
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from chem_operator._experiments import (
    data_loading,
    resolve_data_cache,
    run_context_from_namespace,
)
from chem_operator.datasets import ChemOperatorDataset
from chem_operator.experiments import RunContext, add_run_arguments


def _write_dataset(path, *, n_cases: int = 3, n_steps: int = 7) -> None:
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as h5:
        cases = h5.create_group("cases")
        for case_index in range(n_cases):
            case = cases.create_group(f"{case_index:06d}")
            # Irregular, increasing times so resampling interpolates.
            times = np.cumsum(rng.uniform(0.1, 1.0, n_steps))
            times[0] = 0.0
            coordinates = case.create_group("coordinates")
            coordinates.create_dataset("t", data=times)
            coordinates.create_dataset("x", data=np.linspace(0.0, 1.0, 3))
            fields = case.create_group("fields")
            # Values with no exact float32 form expose any casting difference.
            fields.create_dataset("u", data=rng.normal(size=(n_steps, 3)) / 3.0)
            fields.create_dataset("T", data=900.0 + rng.normal(size=n_steps) / 7.0)
            fields.create_dataset("region", data=np.arange(n_steps, dtype=np.int64))
            # A static field: one value per x, not per time step.
            fields.create_dataset("porosity", data=rng.uniform(0.3, 0.5, 3))
            constants = case.create_group("constants")
            constants.attrs["k"] = 0.1 * (case_index + 1)
            case.attrs["metadata"] = json.dumps({"record_idx": case_index, "units": {"u": "m/s"}})


def _dataset(path, **options) -> ChemOperatorDataset:
    defaults = dict(
        task="next_step",
        coordinate_name="t",
        input_fields=("u", "T", "region", "porosity"),
        output_fields=("u", "T", "region"),
        constant_inputs=("k",),
    )
    return ChemOperatorDataset(path, **{**defaults, **options})


def _assert_same(lazy, cached) -> None:
    if isinstance(lazy, dict):
        assert lazy.keys() == cached.keys()
        for key in lazy:
            _assert_same(lazy[key], cached[key])
    elif isinstance(lazy, torch.Tensor):
        assert lazy.dtype == cached.dtype
        torch.testing.assert_close(lazy, cached, rtol=0, atol=0)
    else:
        assert lazy == cached


def _mutate(sample) -> None:
    for value in sample.values():
        if isinstance(value, dict):
            _mutate(value)
        elif isinstance(value, torch.Tensor):
            value.add_(1)


def _refuse(*args, **kwargs):
    raise AssertionError("read HDF5")


# Values per case in _write_dataset: fields u (7 x 3), T, region and porosity (3),
# coordinates t and x (3).
_VALUES_PER_CASE = 7 * 3 + 7 + 7 + 3 + 7 + 3


@pytest.mark.parametrize("task", ("next_step", "rollout", "operator_cartesian", "field_map"))
@pytest.mark.parametrize(
    ("dtype", "cached_itemsize"),
    (
        (torch.float32, 4),
        (torch.float64, 8),
        (None, 8),
        # NumPy has no bfloat16, so the cache keeps the stored 8-byte values.
        (torch.bfloat16, 8),
    ),
)
def test_preloaded_dataset_behavioral_contract(tmp_path, monkeypatch, task, dtype, cached_itemsize) -> None:
    path = tmp_path / "data.h5"
    _write_dataset(path)
    lazy = _dataset(path, task=task, dtype=dtype)
    cold = _dataset(path, task=task, dtype=dtype, preload=True)
    cached = _dataset(path, task=task, dtype=dtype, preload=True)
    try:
        expected = [lazy[index] for index in range(len(lazy))]
        assert len(cached) == len(expected)

        # The estimate reads HDF5 metadata only, at the itemsize the cache stores.
        with monkeypatch.context() as patch:
            patch.setattr(h5py.Dataset, "__getitem__", _refuse)
            patch.setattr(h5py.Dataset, "__array__", _refuse)
            assert cached.estimated_cache_nbytes() == 3 * _VALUES_PER_CASE * cached_itemsize

        for index, sample in enumerate(expected):
            _assert_same(sample, cached[index])

        # Once warm, samples come from memory and never alias it.
        with monkeypatch.context() as patch:
            patch.setattr(h5py.Group, "__getitem__", _refuse)
            patch.setattr(h5py.Dataset, "__getitem__", _refuse)
            patch.setattr(h5py.Dataset, "__array__", _refuse)
            for index, sample in enumerate(expected):
                served = cached[index]
                _assert_same(sample, served)
                _mutate(served)
                served["metadata"]["units"]["u"] = "mutated"
                _assert_same(sample, cached[index])

            # Workers get the dataset without its warm cache.
            payload = pickle.dumps(cached)
            assert len(payload) == len(pickle.dumps(cold))

        clone = pickle.loads(payload)
        try:
            _assert_same(expected[0], clone[0])
        finally:
            clone.close()
    finally:
        lazy.close()
        cold.close()
        cached.close()


class _Estimated:
    def __init__(self, nbytes: int, closed: list[str], split: str) -> None:
        self.nbytes = nbytes
        self.closed = closed
        self.split = split

    def estimated_cache_nbytes(self) -> int:
        return self.nbytes

    def close(self) -> None:
        self.closed.append(self.split)


def _args(**values) -> argparse.Namespace:
    return argparse.Namespace(**{"data_cache": "auto", "num_workers": 0, **values})


def _available(monkeypatch, nbytes: int) -> None:
    monkeypatch.setattr(
        data_loading.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=nbytes),
    )


@pytest.mark.parametrize(
    ("mode", "num_workers", "concurrent_trials", "available", "ram_fraction", "enabled", "estimate"),
    (
        # Three 100-byte splits against ram_fraction of the free RAM.
        ("auto", 0, 1, 1200, 0.25, True, 300),
        ("auto", 0, 1, 1196, 0.25, False, 300),
        ("auto", 0, 1, 600, 0.5, True, 300),
        # One copy per DataLoader worker and per concurrent tuning trial.
        ("auto", 2, 1, 1200, 0.25, False, 600),
        ("auto", 2, 2, 4800, 0.25, True, 1200),
        ("auto", 0, 3, 3600, 0.25, True, 900),
        # Explicit modes never open a split.
        ("on", 2, 2, 0, 0.25, True, None),
        ("off", 0, 1, 10**12, 0.25, False, None),
    ),
)
def test_auto_cache_memory_budget_scaling(
    monkeypatch, mode, num_workers, concurrent_trials, available, ram_fraction, enabled, estimate,
) -> None:
    opened: list[str] = []
    closed: list[str] = []

    def factory(split):
        opened.append(split)
        return _Estimated(100, closed, split)

    _available(monkeypatch, available)
    args = _args(data_cache=mode, num_workers=num_workers, concurrent_trials=concurrent_trials)
    assert resolve_data_cache(args, factory, ram_fraction=ram_fraction) is enabled
    assert args.cache_data is enabled
    assert args.data_cache_estimate_bytes == estimate
    splits = {"train", "valid", "test"} if mode == "auto" else set()
    assert set(opened) == set(closed) == splits


def test_auto_cache_stays_lazy_when_size_is_unknown(monkeypatch) -> None:
    _available(monkeypatch, 10**12)
    args = _args()
    assert resolve_data_cache(args, lambda split: object()) is False
    assert args.cache_data is False


def test_run_context_carries_workers_and_records_data_loading(tmp_path) -> None:
    parser = argparse.ArgumentParser()
    add_run_arguments(parser, default_runs_root=tmp_path)
    args = parser.parse_args(["--device", "cpu", "--num-workers", "2", "--data-cache", "on"])
    resolve_data_cache(args, lambda split: None)
    context = run_context_from_namespace(args, problem="p", model="m", seed=1)
    with pytest.raises(SystemExit):
        parser.parse_args(["--num-workers", "-1"])

    assert context.num_workers == 2
    assert context.provenance["data_loading"] == {
        "num_workers": 2,
        "data_cache": "on",
        "cache_data": True,
        "cache_estimate_bytes": None,
    }
    assert context.trial("t0").num_workers == 2
    assert context.seed_child(3).num_workers == 2
    with pytest.raises(ValueError):
        RunContext(paths=tmp_path, seed=0, dtype=torch.float32, device="cpu", num_workers=-1)

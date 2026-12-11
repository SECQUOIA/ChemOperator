"""Dataset contract: split factories, reader cleanup, the sample cache, and reader-level --max-cases."""

from __future__ import annotations

import json
import pickle

import h5py
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from chem_operator._experiments import resolve_data_cache
from chem_operator._experiments.data_loading import (
    estimate_cache_nbytes,
    sample_cache_nbytes,
)
from chem_operator._experiments.operator_workflow import opened_datasets
from chem_operator.datasets import ChemOperatorDataset
from chem_operator.experiments import CachedSplit, reader_split


class Reader:
    """A reader that counts reads and refuses any read after ``close()``."""

    def __init__(self, count: int = 3, *, closes: list[str] | None = None, name: str = "",
                 fail_close: bool = False) -> None:
        self.count = count
        self.closed = False
        self.reads = 0
        self.closes = closes
        self.name = name
        self.fail_close = fail_close

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if self.closed:
            raise RuntimeError("read after close")
        if not 0 <= index < self.count:
            raise IndexError(index)
        self.reads += 1
        return {"x": torch.full((2,), float(index))}

    def close(self) -> None:
        self.closed = True
        if self.closes is not None:
            self.closes.append(self.name)
        if self.fail_close:
            raise OSError(f"cannot close {self.name}")


class Doubled(Dataset):
    """An adapter: model-ready samples computed from the reader, plus a non-item method."""

    def __init__(self, reader: Reader) -> None:
        self.reader = reader

    def __len__(self) -> int:
        return len(self.reader)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"y": 2.0 * self.reader[index]["x"]}

    def denormalize_output(self, value: torch.Tensor) -> torch.Tensor:
        return value / 2.0


# --------------------------------------------------------------------------- reader_split


def test_reader_split_closes_the_reader_on_exit() -> None:
    reader = Reader()
    with reader_split(lambda: reader, Doubled) as data:
        assert isinstance(data, Doubled) and not reader.closed
        assert data[1]["y"].tolist() == [2.0, 2.0]
    assert reader.closed


def test_reader_split_closes_the_reader_when_wrap_fails() -> None:
    reader = Reader()

    def broken(_reader):
        raise ValueError("bad adapter")

    with pytest.raises(ValueError, match="bad adapter"):
        with reader_split(lambda: reader, broken):
            pass
    assert reader.closed


def test_cached_split_closes_the_reader_first_and_serves_the_same_samples() -> None:
    with reader_split(lambda: Reader(), Doubled) as lazy:
        expected = [lazy[index] for index in range(len(lazy))]
        expected_batches = list(DataLoader(lazy, batch_size=2))
    reader = Reader()
    with reader_split(lambda: reader, Doubled, cache=True) as cached:
        # Every sample was computed once, then the reader was closed.
        assert isinstance(cached, CachedSplit)
        assert reader.closed and reader.reads == len(reader)
        assert len(cached) == len(expected)
        for index, sample in enumerate(expected):
            assert torch.equal(cached[index]["y"], sample["y"])
        for batch, expected_batch in zip(DataLoader(cached, batch_size=2), expected_batches,
                                         strict=True):
            assert torch.equal(batch["y"], expected_batch["y"])
        # Non-item methods come from the adapter and don't touch the closed reader.
        assert cached.denormalize_output(torch.tensor([4.0])).tolist() == [2.0]
    assert reader.reads == len(reader)


def test_cached_split_forwards_only_public_attributes_and_pickles() -> None:
    cached = CachedSplit(Doubled(Reader()))
    with pytest.raises(AttributeError):
        cached.__missing_dunder__  # pylint: disable=pointless-statement
    restored = pickle.loads(pickle.dumps(cached))
    assert torch.equal(restored[2]["y"], cached[2]["y"])
    assert restored.denormalize_output(torch.tensor([2.0])).tolist() == [1.0]


# --------------------------------------------------------------------------- opened_datasets


def test_opened_datasets_closes_open_splits_when_a_later_factory_fails() -> None:
    closes: list[str] = []
    readers: dict[str, Reader] = {}

    def factory(split):
        if split == "valid":
            raise RuntimeError("cannot open valid")
        readers[split] = Reader(closes=closes, name=split)
        return reader_split(lambda: readers[split], Doubled)

    with pytest.raises(RuntimeError, match="cannot open valid"):
        with opened_datasets(factory, ("train", "valid", "test")):
            pass
    assert closes == ["train"] and "test" not in readers


def test_opened_datasets_closes_open_splits_when_a_later_wrap_fails() -> None:
    closes: list[str] = []

    def wrap(reader):
        if reader.name == "valid":
            raise ValueError("bad valid split")
        return Doubled(reader)

    def factory(split):
        return reader_split(lambda: Reader(closes=closes, name=split), wrap)

    with pytest.raises(ValueError, match="bad valid split"):
        with opened_datasets(factory, ("train", "valid", "test")):
            pass
    # The failed split's own reader is closed too.
    assert sorted(closes) == ["train", "valid"]


def test_opened_datasets_closes_every_split_when_one_close_fails() -> None:
    closes: list[str] = []

    def factory(split):
        return reader_split(lambda: Reader(closes=closes, name=split, fail_close=split == "valid"),
                            Doubled)

    with pytest.raises(OSError, match="cannot close valid"):
        with opened_datasets(factory, ("train", "valid", "test")) as (train, valid, test):
            assert len(train) == len(valid) == len(test) == 3
    assert closes == ["test", "valid", "train"]


def test_opened_datasets_rejects_factories_that_return_pairs() -> None:
    closes: list[str] = []

    def factory(split):
        if split == "valid":
            reader = Reader()
            return reader, Doubled(reader)
        return reader_split(lambda: Reader(closes=closes, name=split), Doubled)

    with pytest.raises(TypeError, match="reader_split"):
        with opened_datasets(factory, ("train", "valid")):
            pass
    assert closes == ["train"]


# --------------------------------------------------------------------------- cache estimate


def test_estimate_counts_the_cached_samples_of_a_split_factory() -> None:
    readers: list[Reader] = []

    def factory(split):
        readers.append(Reader(count=4 if split == "train" else 2))
        return reader_split(lambda: readers[-1], Doubled)

    # Each sample holds two float32 values.
    assert estimate_cache_nbytes(factory, ("train", "valid")) == (4 + 2) * 2 * 4
    assert all(reader.closed for reader in readers)


def test_sample_estimate_counts_shared_and_expanded_buffers_once() -> None:
    grid = torch.zeros(100)

    class Samples(Dataset):
        def __len__(self):
            return 5

        def __getitem__(self, index):
            control = torch.tensor([float(index)])
            return {"grid": grid, "same_grid": grid, "x": control.expand(50), "y": torch.ones(3)}

    # Per sample: x's one-value storage and y's three values; the grid once overall.
    assert sample_cache_nbytes(Samples()) == 5 * (1 + 3) * 4 + 100 * 4


def test_resolve_data_cache_estimates_split_factories(monkeypatch) -> None:
    monkeypatch.setattr(
        "chem_operator._experiments.data_loading.psutil.virtual_memory",
        lambda: type("Memory", (), {"available": 10**12})(),
    )
    args = type("Args", (), {"data_cache": "auto", "num_workers": 0, "concurrent_trials": 2})()
    seen = []

    def factory(split, cache=False):
        seen.append(cache)
        return reader_split(Reader, Doubled, cache=cache)

    assert resolve_data_cache(args, factory) is True
    assert args.data_cache_estimate_bytes == 3 * 3 * 2 * 4 * 2
    assert seen == [False, False, False]


# --------------------------------------------------------------------------- reader --max-cases


def _write_dataset(path, *, n_cases: int = 4, n_steps: int = 6) -> None:
    with h5py.File(path, "w") as h5:
        cases = h5.create_group("cases")
        for case_index in range(n_cases):
            case = cases.create_group(f"{case_index:06d}")
            case.create_group("coordinates").create_dataset(
                "t", data=np.linspace(0.0, 1.0, n_steps))
            case.create_group("fields").create_dataset(
                "u", data=np.arange(n_steps * 2, dtype=np.float64).reshape(n_steps, 2) + 100 * case_index)
            case.create_group("constants").attrs["k"] = float(case_index)
            case.attrs["metadata"] = json.dumps({"record_idx": case_index})


def _reader(path, **options) -> ChemOperatorDataset:
    return ChemOperatorDataset(path, coordinate_name="t", input_fields=("u",), output_fields=("u",),
                               constant_inputs=("k",), **options)


@pytest.mark.parametrize("task", ("next_step", "rollout"))
def test_max_cases_selects_cases_before_windows(tmp_path, task) -> None:
    path = tmp_path / "split.h5"
    _write_dataset(path, n_cases=4, n_steps=6)
    full = _reader(path, task=task)
    limited = _reader(path, task=task, max_cases=2)
    try:
        # Windows = selected cases x one-step pairs per case.
        assert len(full) == 4 * 5
        assert len(limited) == 2 * 5
        assert limited.case_names == ("000000", "000001")
        assert {case for case, _, _ in limited.sample_index} == {"000000", "000001"}
        for index in range(len(limited)):
            expected, actual = full[index], limited[index]
            assert torch.equal(expected["input_fields"]["u"], actual["input_fields"]["u"])
            assert actual["metadata"]["case_index"] == expected["metadata"]["case_index"]
        assert limited.estimated_cache_nbytes() * 2 == full.estimated_cache_nbytes()
        assert limited.manifest()["reader"]["max_cases"] == 2
        assert "max_cases" not in full.manifest()["reader"]
    finally:
        full.close()
        limited.close()


def test_max_cases_above_the_case_count_keeps_every_case(tmp_path) -> None:
    path = tmp_path / "split.h5"
    _write_dataset(path, n_cases=3)
    dataset = _reader(path, task="operator_cartesian", max_cases=10)
    try:
        assert len(dataset) == 3
    finally:
        dataset.close()


@pytest.mark.parametrize("bad", (0, -1, 1.5, True))
def test_max_cases_must_be_a_positive_integer(tmp_path, bad) -> None:
    path = tmp_path / "split.h5"
    _write_dataset(path)
    with pytest.raises(ValueError, match="max_cases"):
        _reader(path, task="next_step", max_cases=bad)

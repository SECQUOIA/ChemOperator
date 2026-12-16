"""Shared contract tests for model-family data adapters."""

from __future__ import annotations

import json

import torch
from torch.utils.data import Dataset

from chem_operator.datasets import DataProcessor, FieldPacker
from chem_operator.models import DeepONetAdapter, ModelDataAdapter


class _TrajectoryDataset(Dataset):
    def __len__(self) -> int:
        return 1

    def __getitem__(self, _index: int):
        return {
            "input_fields": {"u": torch.tensor([1.0])},
            "output_fields": {"u": torch.tensor([2.0, 3.0])},
            "constant_inputs": {"forcing": torch.tensor(4.0)},
            "input_coordinates": {"t": torch.tensor([0.0])},
            "output_coordinates": {"t": torch.tensor([1.0, 2.0])},
            "metadata": {"record_idx": 17},
        }


def test_deeponet_adapter_exposes_model_independent_reference() -> None:
    processor = DataProcessor(
        field_packer=FieldPacker(
            channel_axis="last",
            variable_field_order=("u",),
            constant_field_order=("forcing",),
        )
    )
    adapter = DeepONetAdapter(
        _TrajectoryDataset(),
        processor,
        coordinate_name="t",
        include_constants=True,
        include_initial=True,
    )

    assert isinstance(adapter, ModelDataAdapter)
    assert set(adapter[0]) >= {"branch", "trunk", "target"}

    reference = adapter.reference_item(0)
    assert reference.case_id == 17
    assert reference.labels == ("u",)
    torch.testing.assert_close(
        reference.coordinates, torch.tensor([[0.0], [1.0], [2.0]])
    )
    torch.testing.assert_close(
        reference.values, torch.tensor([[1.0], [2.0], [3.0]])
    )

    # The saved interface definition rebuilds an adapter that serves the same data.
    config = json.loads(json.dumps(adapter.checkpoint_config()))
    rebuilt = DeepONetAdapter(_TrajectoryDataset(), processor, **config)
    assert rebuilt.checkpoint_config() == config
    item, rebuilt_item = adapter[0], rebuilt[0]
    assert rebuilt_item.keys() == item.keys()
    for key in ("branch", "trunk", "target", "coordinate"):
        torch.testing.assert_close(rebuilt_item[key], item[key], rtol=0, atol=0)
    assert rebuilt_item["labels"] == item["labels"]
    rebuilt_reference = rebuilt.reference_item(0)
    torch.testing.assert_close(rebuilt_reference.coordinates, reference.coordinates)
    torch.testing.assert_close(rebuilt_reference.values, reference.values)


def test_deeponet_adapter_log1p_trunk_keeps_physical_reference() -> None:
    processor = DataProcessor(
        field_packer=FieldPacker(
            channel_axis="last",
            variable_field_order=("u",),
            constant_field_order=("forcing",),
        )
    )
    adapter = DeepONetAdapter(
        _TrajectoryDataset(),
        processor,
        coordinate_name="t",
        include_constants=True,
        coordinate_mode="log1p",
        coordinate_scale=0.01,
    )

    expected_coordinate = torch.tensor([0.0, 1.0, 2.0])
    torch.testing.assert_close(
        adapter[0]["trunk"].flatten(),
        torch.log1p(expected_coordinate / 0.01),
    )
    torch.testing.assert_close(
        adapter.reference_item(0).coordinates.flatten(),
        expected_coordinate,
    )
    assert adapter.checkpoint_config()["coordinate_scale"] == 0.01


def test_deeponet_adapter_can_use_constants_only_as_branch_input() -> None:
    processor = DataProcessor(
        field_packer=FieldPacker(
            channel_axis="last",
            variable_field_order=("u",),
            constant_field_order=("forcing",),
        )
    )
    adapter = DeepONetAdapter(
        _TrajectoryDataset(),
        processor,
        coordinate_name="t",
        include_constants=True,
        include_input_state=False,
    )

    torch.testing.assert_close(adapter[0]["branch"], torch.tensor([4.0]))

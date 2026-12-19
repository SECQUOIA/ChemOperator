"""--max-cases selects physical cases at the reader, for training data, rollout windows and normalizers.

--train-fraction does the same for the training split only.

Runs on generated HDF5 splits with three cases each.
"""

from __future__ import annotations

import sys

import pytest
import torch
from experiments.cmr import common as cmr
from experiments.pfr_heat import common as pfr_heat
from experiments.pipe_flow import common as pipe_flow
from experiments.pipe_flow import physics_data
from experiments.pipe_flow_transient import common as transient
from torch.utils.data import Subset

from chem_operator.experiments import (
    CachedSplit,
    parse_operator_args,
    reader_split,
)
from chem_operator.models import fit_fno_zscore_normalizer, fit_zscore_normalizer

SELECTED = 2


def _assert_same(first, second) -> None:
    if isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first:
            _assert_same(first[key], second[key])
    elif isinstance(first, torch.Tensor):
        assert torch.equal(first, second)
    elif isinstance(first, (list, tuple)):
        assert len(first) == len(second)
        for left, right in zip(first, second):
            _assert_same(left, right)
    else:
        assert first == second


def _differs(first, second) -> bool:
    try:
        _assert_same(first, second)
    except AssertionError:
        return True
    return False


# --------------------------------------------------------------------------- normalizers


def test_cmr_normalizer_fits_the_selected_training_cases(operator_data_dir) -> None:
    path = operator_data_dir("cmr") / f"{cmr.PROBLEM_ID}_train.h5"
    normalizer, _, _ = cmr.fit_normalizer(path, SELECTED)
    full = cmr.raw_dataset(path)
    try:
        assert len(full) > SELECTED
        expected = fit_fno_zscore_normalizer(Subset(full, range(SELECTED)),
                                             cmr.INPUT_CHANNELS, cmr.OUTPUT_CHANNELS)
        everything = fit_fno_zscore_normalizer(full, cmr.INPUT_CHANNELS, cmr.OUTPUT_CHANNELS)
    finally:
        full.close()
    _assert_same(normalizer.state_dict(), expected.state_dict())
    assert _differs(normalizer.state_dict(), everything.state_dict())


def test_pfr_heat_normalizers_fit_the_selected_training_cases(operator_data_dir) -> None:
    directory = operator_data_dir("pfr_heat")
    fitted = pfr_heat.fit_training_normalizers(directory, SELECTED)
    full = pfr_heat.raw_dataset(directory, "train")
    try:
        assert len(full) > SELECTED
        expected = pfr_heat.fit_normalizers(Subset(full, range(SELECTED)))
        everything = pfr_heat.fit_normalizers(full)
    finally:
        full.close()
    for normalizer, reference, other in zip(fitted[:2], expected[:2], everything[:2]):
        _assert_same(normalizer.state_dict(), reference.state_dict())
        assert _differs(normalizer.state_dict(), other.state_dict())
    assert fitted[2] == expected[2]


def test_pipe_flow_transient_normalizers_fit_the_selected_trajectories(operator_data_dir) -> None:
    directory = operator_data_dir("pipe_flow_transient")
    field = transient.fit_normalizer(directory, SELECTED)
    rollout = transient.fit_rollout_normalizer(directory, SELECTED)
    trajectories = transient.raw_dataset(directory, "train")
    full_trajectories = transient.rollout_raw_dataset(directory, "train", full_trajectory=True)
    try:
        assert len(trajectories) > SELECTED
        expected_field = fit_fno_zscore_normalizer(
            Subset(trajectories, range(SELECTED)), transient.INPUT_CHANNELS, transient.OUTPUT_CHANNELS)
        all_field = fit_fno_zscore_normalizer(
            trajectories, transient.INPUT_CHANNELS, transient.OUTPUT_CHANNELS)
        expected_rollout = fit_zscore_normalizer(
            Subset(full_trajectories, range(SELECTED)), transient.FIELD_NAMES,
            transient.BRANCH_CONSTANT_NAMES)
    finally:
        trajectories.close()
        full_trajectories.close()
    _assert_same(field.state_dict(), expected_field.state_dict())
    assert _differs(field.state_dict(), all_field.state_dict())
    _assert_same(rollout.state_dict(), expected_rollout.state_dict())


# --------------------------------------------------------------------------- rollout windows


@pytest.mark.parametrize("cache", (False, True))
def test_rollout_windows_come_from_the_selected_trajectories(cache, operator_data_dir) -> None:
    directory = operator_data_dir("pipe_flow_transient")
    normalizer = transient.fit_rollout_normalizer(directory, SELECTED)
    trajectories = transient.rollout_raw_dataset(directory, "train", full_trajectory=True)
    try:
        steps = [trajectories.case_n_steps[name] for name in trajectories.case_names]
        first_cases = trajectories.case_names[:SELECTED]
    finally:
        trajectories.close()
    n_radial = 64
    with transient.open_rollout_split(directory, "train", normalizer, n_radial,
                                      max_cases=SELECTED, cache=cache) as windows:
        # Window count = selected trajectories x one-step pairs per trajectory.
        assert len(windows) == sum(count - 1 for count in steps[:SELECTED])
        assert len(windows) < sum(count - 1 for count in steps)
        reader = (windows.source if cache else windows).dataset
        assert {case for case, _, _ in reader.sample_index} == set(first_cases)
        assert isinstance(windows, CachedSplit) == cache
    # Rollout scoring reads the same selected trajectories.
    scored = transient.rollout_raw_dataset(directory, "test", full_trajectory=True,
                                           max_cases=SELECTED)
    try:
        assert len(scored) == SELECTED
    finally:
        scored.close()


# --------------------------------------------------------------------------- pipe_flow samples


def _pipe_flow_split(directory, wrap, *, cache: bool):
    return reader_split(
        lambda: physics_data.raw_split(directory, "train", max_cases=SELECTED, preload=cache),
        lambda reader: wrap(physics_data.PipeCases(reader)), cache=cache,
    )


@pytest.mark.parametrize("cache", (False, True))
def test_pipe_flow_profile_samples_equal_the_in_memory_tensors(cache, operator_data_dir) -> None:
    directory = operator_data_dir("pipe_flow")
    data = physics_data.load_physics_split(directory, "train", SELECTED)
    statistics = physics_data.fit_physics_normalization(data)
    old = data.normalized(statistics)
    with _pipe_flow_split(directory, lambda cases: physics_data.PipeProfileDataset(cases, statistics),
                          cache=cache) as split:
        for index in range(SELECTED):
            points = old.target.shape[1]
            _assert_same(split[index], {
                "x": old.branch[index, :, None].expand(-1, points),
                "y": old.target_normalized[index].transpose(0, 1).contiguous(),
                "r": old.coordinates[index, :, 0],
                "radius": old.radius[index].reshape(()),
                "viscosity": old.viscosity[index].reshape(()),
                "pressure_gradient": old.pressure_gradient[index].reshape(()),
            })
        # The in-memory rows give the same samples as the reader.
        in_memory = physics_data.PipeProfileDataset(data, statistics)
        for index in range(SELECTED):
            _assert_same(split[index], in_memory[index])
        torch.testing.assert_close(split.denormalize_output(split[0]["y"]), old.target[0].transpose(0, 1))


# --------------------------------------------------------------------------- --train-fraction


def _pfr_heat_setup(args):
    # The split sizes do not depend on which cases the normalizers saw.
    return None, [pfr_heat.split_factory(args, *pfr_heat.fit_training_normalizers(args.data_dir))]


def _pipe_flow_setup(args):
    normalizer = pipe_flow.prepare_normalizer(args)
    return normalizer.state_dict(), [pipe_flow.split_factory(args, normalizer)]


def _pipe_flow_transient_setup(args):
    field = transient.fit_normalizer(args.data_dir)
    rollout, n_radial = transient.prepare_rollout_run(args)
    return rollout.state_dict(), [transient.field_split_factory(args, field),
                                  transient.rollout_split_factory(args, rollout, n_radial)]


def _run_data(module, setup, directory, monkeypatch, *flags):
    """Return the training normalizer state and each split factory's split lengths."""
    monkeypatch.setattr(sys, "argv", ["model.py", "--data-dir", str(directory), *flags])
    state, factories = setup(parse_operator_args(module.PROBLEM))
    lengths = {}
    for split in ("train", "valid", "test"):
        lengths[split] = []
        for factory in factories:
            with factory(split, False) as data:
                lengths[split].append(len(data))
    return state, lengths


@pytest.mark.parametrize(
    ("problem", "module", "setup"),
    (("pfr_heat", pfr_heat, _pfr_heat_setup),
     ("pipe_flow", pipe_flow, _pipe_flow_setup),
     ("pipe_flow_transient", transient, _pipe_flow_transient_setup)),
)
def test_train_fraction_limits_only_the_training_split(
    problem, module, setup, operator_data_dir, monkeypatch,
) -> None:
    directory = operator_data_dir(problem)
    full_state, full = _run_data(module, setup, directory, monkeypatch)
    # ceil(0.5 x 3) training cases: the same ones --max-cases selects.
    state, fraction = _run_data(module, setup, directory, monkeypatch, "--train-fraction", "0.5")
    selected_state, selected = _run_data(module, setup, directory, monkeypatch,
                                         "--max-cases", str(SELECTED))

    assert fraction["train"] == selected["train"]
    assert all(part < whole for part, whole in zip(fraction["train"], full["train"]))
    assert (fraction["valid"], fraction["test"]) == (full["valid"], full["test"])
    if state is not None:
        _assert_same(state, selected_state)
        assert _differs(state, full_state)

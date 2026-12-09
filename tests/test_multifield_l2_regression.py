"""Regression tests for multi-field relative L2 metrics and per-field reporting (#47)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from chem_operator._experiments.evaluation import evaluate_deeponet
from chem_operator._experiments.metrics import StreamingMultiFieldMetrics
from chem_operator._experiments.operator_workflow import evaluate_fields
from chem_operator._experiments.types import RunContext, RunPaths
from chem_operator._normalization.zscore import ZScoreNormalizer


class _StubDeepONetData:
    def __init__(self, target: torch.Tensor):
        self._target = target

    def __len__(self) -> int:
        return self._target.shape[0]

    def __getitem__(self, index: int) -> dict:
        return {
            "target": self._target[index],
            "coordinate": np.linspace(0.0, 1.0, self._target.shape[1], dtype=np.float32),
            "labels": ("P", "T", "X_0"),
        }


class _StubTrainer:
    def __init__(self, prediction: torch.Tensor):
        self._prediction = prediction

    def predict(self, data, context, *, batch_size=None):
        return self._prediction


def test_evaluate_deeponet_reports_per_field_and_normalized_relative_l2(tmp_path):
    """Multi-field evaluation exposes normalized_relative_l2 and per-field errors even when one field dominates scale."""
    norm = ZScoreNormalizer(
        stats={
            "mean": {
                "P": torch.tensor([1.0e5], dtype=torch.float32),
                "T": torch.tensor([1.0e3], dtype=torch.float32),
                "X_0": torch.tensor([0.5], dtype=torch.float32),
            },
            "std": {
                "P": torch.tensor([1.0e4], dtype=torch.float32),
                "T": torch.tensor([1.0e2], dtype=torch.float32),
                "X_0": torch.tensor([0.1], dtype=torch.float32),
            },
            "mean_delta": {
                "P": torch.tensor([0.0], dtype=torch.float32),
                "T": torch.tensor([0.0], dtype=torch.float32),
                "X_0": torch.tensor([0.0], dtype=torch.float32),
            },
            "std_delta": {
                "P": torch.tensor([1.0], dtype=torch.float32),
                "T": torch.tensor([1.0], dtype=torch.float32),
                "X_0": torch.tensor([1.0], dtype=torch.float32),
            },
        },
        variable_field_order=("P", "T", "X_0"),
    )

    target_norm = torch.ones(2, 5, 3, dtype=torch.float32)
    # P has zero error; T and X_0 have 50% normalized error.
    pred_norm = target_norm.clone()
    pred_norm[:, :, 1] = 0.5
    pred_norm[:, :, 2] = 0.5

    context = RunContext(
        paths=RunPaths(tmp_path / "r0"),
        seed=1,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    outcome = evaluate_deeponet(
        _StubTrainer(pred_norm),
        _StubDeepONetData(target_norm),
        context,
        normalizer=norm,
        reconstruction_cases=1,
    )
    # Pooled physical relative_l2 is < 1e-3 because P~1e5 dominates.
    assert outcome.metrics["relative_l2"] < 1.0e-3
    # Normalized relative_l2 captures the 50% error on 2 of 3 channels: sqrt(2 * 0.5^2 / 3) = sqrt(1/6).
    assert outcome.metrics["normalized_relative_l2"] == pytest.approx(np.sqrt(1.0 / 6.0), rel=1.0e-5)
    assert outcome.metrics["normalized_relative_l2_P"] == pytest.approx(0.0, abs=1.0e-6)
    assert outcome.metrics["normalized_relative_l2_T"] == pytest.approx(0.5, rel=1.0e-5)
    assert outcome.metrics["normalized_relative_l2_X_0"] == pytest.approx(0.5, rel=1.0e-5)
    assert outcome.metrics["P/relative_l2"] == pytest.approx(0.0, abs=1.0e-6)
    # Physical T: target = 1100, pred = 1050 -> relative_l2 = 50 / 1100
    assert outcome.metrics["T/relative_l2"] == pytest.approx(50.0 / 1100.0, rel=1.0e-5)
    # Physical X_0: target = 0.6, pred = 0.55 -> relative_l2 = 0.05 / 0.6
    assert outcome.metrics["X_0/relative_l2"] == pytest.approx(0.05 / 0.6, rel=1.0e-5)


def test_streaming_multifield_metrics_batches_match_full_tensor_and_channel_axes():
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=5.0, scale=2.0, size=(6, 4, 8))
    pred = ref + rng.normal(scale=0.25, size=ref.shape)
    nref = rng.normal(size=ref.shape)
    npred = nref + rng.normal(scale=0.1, size=ref.shape)

    labels = ("f0", "f1", "f2", "f3")
    full = StreamingMultiFieldMetrics(labels, channel_axis=1)
    full.update(pred, ref, normalized_prediction=npred, normalized_target=nref)

    batched = StreamingMultiFieldMetrics(labels, channel_axis=1)
    for start, end in ((0, 2), (2, 5), (5, 6)):
        batched.update(
            pred[start:end],
            ref[start:end],
            normalized_prediction=npred[start:end],
            normalized_target=nref[start:end],
        )

    assert batched.compute() == pytest.approx(full.compute(), rel=1.0e-12, abs=1.0e-12)

    # Channel-last physical + channel-first normalized (matches CSTR/PFR/PackedBed FNO evaluators)
    mixed = StreamingMultiFieldMetrics(labels, channel_axis=-1)
    mixed.update(
        np.moveaxis(pred, 1, -1),
        np.moveaxis(ref, 1, -1),
        normalized_prediction=npred,
        normalized_target=nref,
        normalized_channel_axis=1,
    )
    assert mixed.compute() == pytest.approx(full.compute(), rel=1.0e-12, abs=1.0e-12)


def test_evaluate_fields_emits_normalized_relative_l2_by_default(tmp_path):
    class _FieldData(Dataset):
        def __len__(self):
            return 2

        def __getitem__(self, idx):
            return {
                "x": torch.zeros(2, 4, dtype=torch.float32),
                "y": torch.ones(2, 4, dtype=torch.float32),
                "z": torch.linspace(0.0, 1.0, 4, dtype=torch.float32),
            }

        def denormalize_output(self, tensor):
            scales = torch.tensor([1.0e5, 1.0], dtype=tensor.dtype).view(1, 2, 1)
            return tensor * scales

    class _Model(torch.nn.Module):
        def forward(self, x):
            out = torch.ones_like(x)
            out[:, 1, :] = 0.5
            return out

    class _Trainer:
        model = _Model()
        config = {"batch_size": 2}

    context = RunContext(
        paths=RunPaths(tmp_path / "r0"),
        seed=1,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    outcome = evaluate_fields(
        _Trainer(),
        _FieldData(),
        context,
        labels=("P", "X"),
        coordinate_names=("z",),
        cases=1,
    )
    assert outcome.metrics["normalized_relative_l2"] == pytest.approx(np.sqrt(1.0 / 8.0), rel=1.0e-5)
    assert outcome.metrics["pooled_physical_relative_l2"] == pytest.approx(outcome.metrics["relative_l2"])
    assert outcome.metrics["normalized_relative_l2_P"] == pytest.approx(0.0, abs=1.0e-6)
    assert outcome.metrics["normalized_relative_l2_X"] == pytest.approx(0.5, rel=1.0e-5)
    assert outcome.metrics["X/relative_l2"] == pytest.approx(0.5, rel=1.0e-5)


def test_streaming_multifield_metrics_validation_and_atomic_rollback():
    with pytest.raises(ValueError, match="non-empty"):
        StreamingMultiFieldMetrics([])
    with pytest.raises(ValueError, match="unique"):
        StreamingMultiFieldMetrics(["A", "A"])
    with pytest.raises(ValueError, match="eps"):
        StreamingMultiFieldMetrics(["A"], eps=0.0)

    acc = StreamingMultiFieldMetrics(("A", "B"), channel_axis=1)
    with pytest.raises(RuntimeError, match="No observations"):
        acc.compute()

    # Seed with one valid batch
    phys_ref = np.ones((2, 2, 4), dtype=np.float64)
    phys_pred = phys_ref.copy()
    phys_pred[:, 1, :] = 1.5
    norm_ref = np.ones((2, 2, 4), dtype=np.float64)
    norm_pred = norm_ref.copy()
    norm_pred[:, 1, :] = 0.5
    acc.update(phys_pred, phys_ref, normalized_prediction=norm_pred, normalized_target=norm_ref)
    snapshot = acc.compute()

    # Every rejected update must leave accumulated metrics completely unchanged!
    with pytest.raises(ValueError, match="both be provided"):
        acc.update(phys_pred, phys_ref, normalized_prediction=norm_pred)
    assert acc.compute() == snapshot

    with pytest.raises(ValueError, match="mix update"):
        acc.update(phys_pred, phys_ref)
    assert acc.compute() == snapshot

    with pytest.raises(ValueError, match="out of bounds"):
        acc.update(
            phys_pred,
            phys_ref,
            normalized_prediction=norm_pred,
            normalized_target=norm_ref,
            normalized_channel_axis=3,
        )
    assert acc.compute() == snapshot

    with pytest.raises(ValueError, match="match in batch, channel, and spatial"):
        acc.update(
            phys_pred,
            phys_ref,
            normalized_prediction=norm_pred[:1],
            normalized_target=norm_ref[:1],
        )
    assert acc.compute() == snapshot

    with pytest.raises(ValueError, match="finite"):
        bad = norm_pred.copy()
        bad[0, 0, 0] = np.nan
        acc.update(phys_pred, phys_ref, normalized_prediction=bad, normalized_target=norm_ref)
    assert acc.compute() == snapshot

    # Physical-only mode + zero-norm eps clamping
    phys_only = StreamingMultiFieldMetrics(("A",), channel_axis=1)
    phys_only.update(np.ones((2, 1, 3)), np.ones((2, 1, 3)))
    res = phys_only.compute()
    assert "normalized_relative_l2" not in res
    assert res["pooled_physical_relative_l2"] == pytest.approx(0.0)
    assert res["A/relative_l2"] == pytest.approx(0.0)

    zero_norm = StreamingMultiFieldMetrics(("A",), channel_axis=1, eps=1.0e-4)
    zero_norm.update(
        np.ones((1, 1, 1)),
        np.ones((1, 1, 1)),
        normalized_prediction=np.array([[[1.0e-4]]]),
        normalized_target=np.zeros((1, 1, 1)),
    )
    assert zero_norm.compute()["normalized_relative_l2"] == pytest.approx(1.0)


def test_evaluate_deeponet_handles_squeezed_single_field_and_rejects_mismatch(tmp_path):
    class _SqueezedData:
        def __init__(self, n_points: int = 5):
            self.n_points = n_points

        def __len__(self):
            return 2

        def __getitem__(self, idx):
            del idx
            return {
                "target": torch.ones(self.n_points, 1, dtype=torch.float32),
                "coordinate": np.linspace(0.0, 1.0, self.n_points, dtype=np.float32),
                "labels": ("u",),
            }

    class _SqueezedNorm(ZScoreNormalizer):
        def denormalize_flattened(self, x, mode):
            del mode
            return x.squeeze(-1)

    squeezed_norm = _SqueezedNorm(
        stats={
            "mean": {"u": torch.tensor([0.0], dtype=torch.float32)},
            "std": {"u": torch.tensor([1.0], dtype=torch.float32)},
            "mean_delta": {"u": torch.tensor([0.0], dtype=torch.float32)},
            "std_delta": {"u": torch.tensor([1.0], dtype=torch.float32)},
        },
        variable_field_order=("u",),
    )
    context = RunContext(
        paths=RunPaths(tmp_path / "r1"),
        seed=1,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    outcome = evaluate_deeponet(
        _StubTrainer(torch.ones(2, 5, 1, dtype=torch.float32) * 0.5),
        _SqueezedData(),
        context,
        normalizer=squeezed_norm,
        reconstruction_cases=1,
    )
    assert outcome.metrics["normalized_relative_l2"] == pytest.approx(0.5, rel=1.0e-5)
    assert outcome.metrics["normalized_relative_l2_u"] == pytest.approx(0.5, rel=1.0e-5)
    assert outcome.metrics["u/relative_l2"] == pytest.approx(0.5, rel=1.0e-5)

    # Single-point, single-field case where normalized is (B, 1, 1) and physical is squeezed (B, 1).
    single_point = evaluate_deeponet(
        _StubTrainer(torch.ones(2, 1, 1, dtype=torch.float32) * 0.5),
        _SqueezedData(n_points=1),
        context,
        normalizer=squeezed_norm,
        reconstruction_cases=1,
    )
    assert single_point.metrics["normalized_relative_l2"] == pytest.approx(0.5, rel=1.0e-5)
    assert single_point.metrics["u/relative_l2"] == pytest.approx(0.5, rel=1.0e-5)

    class _BadLabelData(_StubDeepONetData):
        def __getitem__(self, index):
            item = super().__getitem__(index)
            item["labels"] = ("P", "T")  # Only 2 labels for 3-channel target
            return item

    norm3 = ZScoreNormalizer(
        stats={
            "mean": {"P": 0.0, "T": 0.0, "X_0": 0.0},
            "std": {"P": 1.0, "T": 1.0, "X_0": 1.0},
            "mean_delta": {"P": 0.0, "T": 0.0, "X_0": 0.0},
            "std_delta": {"P": 1.0, "T": 1.0, "X_0": 1.0},
        },
        variable_field_order=("P", "T", "X_0"),
    )
    with pytest.raises(ValueError, match="does not match labels"):
        evaluate_deeponet(
            _StubTrainer(torch.ones(2, 5, 3, dtype=torch.float32)),
            _BadLabelData(torch.ones(2, 5, 3, dtype=torch.float32)),
            context,
            normalizer=norm3,
            reconstruction_cases=1,
        )


def test_pooled_physical_vs_mean_per_case_normalized_distinguishable_on_unequal_norms():
    """Unequal case norms distinguish pooled physical relative_l2 from mean-per-case normalized_relative_l2."""
    # Case 0: norm = 1, 100% error (err = 1)
    # Case 1: norm = 10, 0% error (err = 0)
    # Mean per-case normalized relative L2 = 0.5 * (1.0 + 0.0) = 0.5
    # Pooled physical relative L2 = sqrt(1 / (1 + 100)) = 1 / sqrt(101) ~ 0.0995
    ref = np.array([[[1.0]], [[10.0]]], dtype=np.float64)
    pred = np.array([[[0.0]], [[10.0]]], dtype=np.float64)
    acc = StreamingMultiFieldMetrics(("A",), channel_axis=1)
    acc.update(pred, ref, normalized_prediction=pred, normalized_target=ref)
    scores = acc.compute()
    assert scores["normalized_relative_l2"] == pytest.approx(0.5)
    assert scores["pooled_physical_relative_l2"] == pytest.approx(1.0 / np.sqrt(101.0))
    assert scores["relative_l2"] == pytest.approx(scores["pooled_physical_relative_l2"])
    assert abs(scores["normalized_relative_l2"] - scores["pooled_physical_relative_l2"]) > 0.35

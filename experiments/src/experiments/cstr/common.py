"""Shared CSTR dataset and DeepONet experiment configuration."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from chem_operator.datasets import (
    ChemOperatorDataset,
    DataProcessor,
    FieldPacker,
    NormalizationConfig,
    TargetTransformConfig,
    TrajectoryResamplingDataset,
)
from experiments.paths import problem_paths
from chem_operator.experiments import (
    OperatorProblem,
    fingerprint_path,
    parse_operator_args,
    reader_split,
)
from chem_operator.models import (
    DeepONetAdapter,
    fit_zscore_normalizer,
)
from chem_operator.normalization import ZScoreNormalizer


PROBLEM_ID = "cstr_non_isothermal"
FIELDS = ("T", "P", "X")
CONSTANTS = ("heat_transfer_coefficient",)
UNITS = {"T": "K", "P": "Pa", "X": "-"}

COORDINATE_STRIDE = 1
LOG_TIME_POINTS = 501
LOG_TIME_FINAL = 100.0
LOG_TIME_SCALE = 1.0e-2

# Defaults for --tune-epochs and --samples. Final training runs 2 x --tune-epochs
# unless --epochs is given (see chem_operator.experiments.final_epochs).
MAX_EPOCHS = 40
NUM_SAMPLES = 15
PIN_MEMORY = torch.cuda.is_available()


def parse_args(*, description: str | None = None) -> argparse.Namespace:
    return parse_operator_args(PROBLEM, description=description or __doc__)


def log_time_grid() -> np.ndarray:
    normalized = np.linspace(0.0, 1.0, LOG_TIME_POINTS)
    grid = LOG_TIME_SCALE * np.expm1(
        normalized * np.log1p(LOG_TIME_FINAL / LOG_TIME_SCALE)
    )
    grid[0] = 0.0
    grid[-1] = LOG_TIME_FINAL
    return grid


def raw_dataset(
    data_dir: Path, split: str, *, max_cases: int | None = None
) -> TrajectoryResamplingDataset:
    """Read the first ``max_cases`` cases of one split, resampled onto the log-time grid.

    The raw arrays are never preloaded: each case is one sample, so a cached
    split reads it once anyway, and the raw adaptive-step arrays are not
    needed after resampling.
    """
    raw = ChemOperatorDataset(
        data_dir / f"{PROBLEM_ID}_{split}.h5",
        task="operator_cartesian",
        coordinate_name="t",
        input_fields=FIELDS,
        output_fields=FIELDS,
        constant_inputs=CONSTANTS,
        n_steps_input=1,
        n_steps_output=1,
        index_stride=COORDINATE_STRIDE,
        dtype=torch.float32,
        max_cases=max_cases,
    )
    return TrajectoryResamplingDataset(
        raw,
        coordinate_name="t",
        target_coordinate=log_time_grid(),
    )


def adapter(dataset: Dataset, normalizer: ZScoreNormalizer) -> DeepONetAdapter:
    processor = DataProcessor(
        field_packer=FieldPacker(
            channel_axis="last",
            variable_field_order=FIELDS,
            constant_field_order=CONSTANTS,
        ),
        normalizer=normalizer,
        normalization_config=NormalizationConfig(enabled=True),
        target_transform=TargetTransformConfig(mode="state"),
    )
    return DeepONetAdapter(
        dataset,
        processor,
        format="cartesian_product",
        coordinate_name="t",
        include_constants=True,
        coordinate_mode="log1p",
        coordinate_scale=LOG_TIME_SCALE,
    )


def resampled_dataset_fingerprint(data_dir: Path, split: str) -> str:
    source = fingerprint_path(data_dir / f"{PROBLEM_ID}_{split}.h5")
    payload = {
        "source": source,
        "method": "linear",
        "coordinate": "t",
        "points": LOG_TIME_POINTS,
        "final": LOG_TIME_FINAL,
        "scale": LOG_TIME_SCALE,
        "trunk_transform": "log1p",
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


PROBLEM = OperatorProblem(
    problem_id=PROBLEM_ID,
    fields=FIELDS,
    units=UNITS,
    coordinates=("t",),
    protocol="operator-cartesian-logtime-v1",
    fingerprint=resampled_dataset_fingerprint,
    tune_epochs=MAX_EPOCHS,
    samples=NUM_SAMPLES,
    **problem_paths("cstr"),
)


def prepare_normalizer(args: argparse.Namespace) -> ZScoreNormalizer:
    """Fit normalization once on the driver, on the selected training cases (``--max-cases``)."""
    raw = raw_dataset(args.data_dir, "train", max_cases=args.max_cases)
    try:
        normalizer = fit_zscore_normalizer(
            DataLoader(raw, batch_size=None, shuffle=False),
            FIELDS,
            CONSTANTS,
        )
    finally:
        raw.close()
    return normalizer


def split_factory(args: argparse.Namespace, normalizer: ZScoreNormalizer):
    """Return the DeepONet runs' ``open_split(split, cache)``; ``run_operator`` resolves ``--data-cache``."""
    def factory(split, cache):
        return reader_split(
            lambda: raw_dataset(args.data_dir, split, max_cases=args.max_cases),
            lambda raw: adapter(raw, normalizer),
            cache=cache,
        )

    return factory

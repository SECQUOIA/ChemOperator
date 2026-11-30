"""Shared PFR-chain dataset and operator experiment configuration."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Iterator

import torch
from torch.utils.data import DataLoader, Dataset, Subset

from chem_operator.datasets import (
    ChemOperatorDataset,
    DataProcessor,
    FieldPacker,
    NormalizationConfig,
    TargetTransformConfig,
)
from experiments.paths import problem_paths
from chem_operator.experiments import (
    OperatorProblem,
    RunContext,
    TuningConfig,
    build_tuning_config,
    parse_operator_args,
    resolve_data_cache,
    tuning_resources,
)
from chem_operator.models import (
    DeepONetAdapter,
    fit_zscore_normalizer,
)
from chem_operator.normalization import ZScoreNormalizer


PROBLEM_ID = "pfr_chain"
FIELDS = ("T", "P", "X", "velocity")
CONSTANTS = (
    "length",
    "area",
    "inlet_velocity",
    "pressure_controller_K",
    "phi",
    "ar_o2_ratio",
)
UNITS = {"T": "K", "P": "Pa", "X": "-", "velocity": "m/s"}

COORDINATE_STRIDE = 4
SEED = 42

# Defaults for --tune-epochs and --samples. Final training runs 2 x --tune-epochs
# unless --epochs is given (see chem_operator.experiments.final_epochs).
MAX_EPOCHS = 40
NUM_SAMPLES = 15
PIN_MEMORY = torch.cuda.is_available()

PROBLEM = OperatorProblem(
    problem_id=PROBLEM_ID,
    fields=FIELDS,
    units=UNITS,
    coordinates=("z",),
    protocol="operator-cartesian-v1",
    tune_epochs=MAX_EPOCHS,
    samples=NUM_SAMPLES,
    **problem_paths("pfr"),
)


def parse_args(*, description: str | None = None) -> argparse.Namespace:
    args = parse_operator_args(
        PROBLEM,
        description=description or __doc__,
    )
    resolve_data_cache(args, partial(raw_dataset, args.data_dir))
    return args


def raw_dataset(
    data_dir: Path, split: str, *, preload: bool = False, max_cases: int | None = None
) -> ChemOperatorDataset:
    return ChemOperatorDataset(
        data_dir / f"{PROBLEM_ID}_{split}.h5",
        task="operator_cartesian",
        coordinate_name="z",
        input_fields=FIELDS,
        output_fields=FIELDS,
        constant_inputs=CONSTANTS,
        n_steps_input=1,
        n_steps_output=1,
        index_stride=COORDINATE_STRIDE,
        dtype=torch.float32,
        preload=preload,
        max_cases=max_cases,
    )


def limited(dataset: Dataset, maximum: int | None) -> Dataset:
    """Return the first *maximum* cases (``--max-cases``), or all of them."""
    if maximum is None:
        return dataset
    return Subset(dataset, range(min(maximum, len(dataset))))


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
        coordinate_name="z",
        include_constants=True,
    )


def prepare_normalizer(args: argparse.Namespace) -> ZScoreNormalizer:
    """Fit normalization on the selected training cases."""
    raw = raw_dataset(args.data_dir, "train")
    try:
        normalizer = fit_zscore_normalizer(
            DataLoader(limited(raw, args.max_cases), batch_size=None, shuffle=False),
            FIELDS,
            CONSTANTS,
        )
    finally:
        raw.close()
    return normalizer


@contextmanager
def tuning_data(
    context: RunContext,
    *,
    args: argparse.Namespace,
    normalizer: ZScoreNormalizer,
) -> Iterator[tuple[DeepONetAdapter, DeepONetAdapter]]:
    del context
    cache_data = getattr(args, "cache_data", False)
    train_raw = raw_dataset(args.data_dir, "train", preload=cache_data)
    valid_raw = raw_dataset(args.data_dir, "valid", preload=cache_data)
    try:
        yield (
            adapter(limited(train_raw, args.max_cases), normalizer),
            adapter(limited(valid_raw, args.max_cases), normalizer),
        )
    finally:
        train_raw.close()
        valid_raw.close()


@contextmanager
def final_data(
    args: argparse.Namespace,
    *,
    normalizer: ZScoreNormalizer,
) -> Iterator[tuple[DeepONetAdapter, DeepONetAdapter, DeepONetAdapter]]:
    cache_data = getattr(args, "cache_data", False)
    raw = tuple(
        raw_dataset(args.data_dir, split, preload=cache_data)
        for split in ("train", "valid", "test")
    )
    try:
        yield tuple(  # type: ignore[misc]
            adapter(limited(item, args.max_cases), normalizer) for item in raw
        )
    finally:
        for item in raw:
            item.close()


def tuning_settings(
    args: argparse.Namespace, context: RunContext, *, tune_metric: str
) -> TuningConfig:
    """Tuning policy of the hand-built scripts here; resources come from the CLI flags.

    ``tune_metric`` is the reported key that trials are ranked on.
    """
    return build_tuning_config(
        metric=tune_metric,
        samples=args.samples,
        epochs=args.tune_epochs,
        seed=context.seed,
        device=context.device,
        **tuning_resources(args),
        temp_dir=PROBLEM.ray_dir,
    )

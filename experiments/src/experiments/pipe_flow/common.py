"""Shared pipe-flow dataset and DeepONet experiment configuration."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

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
    parse_operator_args,
    reader_split,
)
from chem_operator.models import (
    DeepONetAdapter,
    fit_zscore_normalizer,
)
from chem_operator.normalization import ZScoreNormalizer


PROBLEM_ID = "pipe_flow"
FIELDS = ("velocity",)
CONSTANTS = ("radius", "length", "dynamic_viscosity", "pressure_drop")
UNITS = {"velocity": "m/s"}

# Defaults for --tune-epochs and --samples. Final training runs 2 x --tune-epochs
# unless --epochs is given (see chem_operator.experiments.final_epochs).
MAX_EPOCHS = 20
NUM_SAMPLES = 15
PIN_MEMORY = torch.cuda.is_available()

PROBLEM = OperatorProblem(
    problem_id=PROBLEM_ID,
    fields=FIELDS,
    units=UNITS,
    coordinates=("r",),
    protocol="operator-cartesian-v1",
    tune_epochs=MAX_EPOCHS,
    samples=NUM_SAMPLES,
    **problem_paths("pipe_flow"),
)


def parse_args() -> argparse.Namespace:
    return parse_operator_args(PROBLEM, description=__doc__)


def raw_dataset(
    data_dir: Path, split: str, *, preload: bool = False, max_cases: int | None = None
) -> ChemOperatorDataset:
    return ChemOperatorDataset(
        data_dir / f"{PROBLEM_ID}_{split}.h5",
        task="operator_cartesian",
        coordinate_name="r",
        input_fields=FIELDS,
        output_fields=FIELDS,
        constant_inputs=CONSTANTS,
        n_steps_input=1,
        n_steps_output=1,
        dtype=torch.float32,
        preload=preload,
        max_cases=max_cases,
    )


def adapter(dataset: ChemOperatorDataset, normalizer: ZScoreNormalizer) -> DeepONetAdapter:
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
        coordinate_name="r",
        include_constants=True,
        include_input_state=False,
        coordinate_mode="relative",
    )


def prepare_normalizer(args: argparse.Namespace) -> ZScoreNormalizer:
    """Fit normalization on the selected training cases (``--max-cases``)."""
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
            lambda: raw_dataset(args.data_dir, split, preload=cache, max_cases=args.max_cases),
            lambda raw: adapter(raw, normalizer),
            cache=cache,
        )

    return factory

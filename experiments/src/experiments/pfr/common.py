"""Shared PFR-chain dataset and operator experiment configuration."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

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
    reader_split,
    split_max_cases,
)
from chem_operator.models import (
    DeepONetAdapter,
    fit_zscore_normalizer,
)
from chem_operator.normalization import ZScoreNormalizer


PROBLEM_ID = "pfr_chain"
FIELDS = ("T", "P", "X", "velocity")
# The models also get the z=0 inlet state, which already carries T0, P0 and u0,
# so only the mixture parameters are added as constants. length, area and
# pressure_controller_K are fixed in generate_dataset.py, so they are left out.
# The generator still stores them in every file. If a dataset varies any of
# them, add it back here. The FNO sees z only as a [0, 1] grid, so a varied
# length must be a constant for it to learn the reactor's scale.
CONSTANTS = ("phi", "ar_o2_ratio")
UNITS = {"T": "K", "P": "Pa", "X": "-", "velocity": "m/s"}

# Models use every 2nd of the 201 stored points (z=0 plus 200 reactors).
# The stride must divide n_steps (200), or the grid stops short of z=L.
COORDINATE_STRIDE = 2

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
    """Fit normalization on the selected training cases (``--max-cases``)."""
    raw = raw_dataset(args.data_dir, "train", max_cases=split_max_cases(args, "train"))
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
            lambda: raw_dataset(args.data_dir, split, preload=cache, max_cases=split_max_cases(args, split)),
            lambda raw: adapter(raw, normalizer),
            cache=cache,
        )

    return factory

"""Tune, train, and evaluate a POD-DeepONet on fixed-mesh Q2D fields."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import torch

from chem_operator.models import PODTransform, fit_incremental_pod_dataset
from chem_operator.normalization import ZScoreNormalizer
from chem_operator.experiments import parse_operator_args, split_max_cases
from experiments.q2d.common import (
    PROBLEM,
    deeponet_data,
    deeponet_search_space,
    prepare_deeponet_data,
    run_deeponet,
)

MODEL_ID = "pod_deeponet"
POD_VARIANCE_THRESHOLD = 0.999


def prepare_pod(
    data_dir: Path,
    normalizer: ZScoreNormalizer,
    geometry: tuple[float, float],
    coordinates: tuple[torch.Tensor, torch.Tensor],
    max_cases: int | None = None,
) -> PODTransform:
    """Fit a joint spatial/channel basis using only selected training cases."""
    with deeponet_data(
        data_dir, ("train",), normalizer, geometry, coordinates, max_cases,
    ) as (training,):
        if len(training) < 2:
            raise ValueError("Q2D POD fitting requires at least two training cases.")
        return fit_incremental_pod_dataset(
            training, variance_threshold=POD_VARIANCE_THRESHOLD,
        )


def search_space(pod_components: int) -> dict[str, Any]:
    space = deeponet_search_space()
    space.update({"latent_width": pod_components, "trunk_hidden_layers": 0})
    return space


def main() -> None:
    args = parse_operator_args(PROBLEM, description=__doc__)
    train_cases = split_max_cases(args, "train")
    norm_started = time.perf_counter()
    normalizer, geometry, coordinates = prepare_deeponet_data(args.data_dir, train_cases)
    normalizer_seconds = time.perf_counter() - norm_started
    pod_started = time.perf_counter()
    pod = prepare_pod(args.data_dir, normalizer, geometry, coordinates, train_cases)
    pod_seconds = time.perf_counter() - pod_started
    run_deeponet(
        args, MODEL_ID, search_space(pod.n_components), normalizer, geometry,
        coordinates, pod=pod,
        prep_timings={
            "normalizer_seconds": normalizer_seconds,
            "pod_seconds": pod_seconds,
        },
    )


if __name__ == "__main__":
    main()

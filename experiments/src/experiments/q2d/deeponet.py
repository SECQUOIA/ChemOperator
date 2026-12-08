"""Tune, train, and evaluate a direct DeepONet on fixed-mesh Q2D fields."""

from __future__ import annotations

from typing import Any
import time

from ray import tune

from chem_operator.experiments import parse_operator_args, split_max_cases
from experiments.q2d.common import (
    PROBLEM,
    deeponet_search_space,
    prepare_deeponet_data,
    run_deeponet,
)

MODEL_ID = "deeponet"


def search_space() -> dict[str, Any]:
    space = deeponet_search_space()
    space.update({
        "latent_width": tune.choice([16, 32, 64]),
        "trunk_hidden_layers": tune.choice([2, 3, 4]),
    })
    return space


def main() -> None:
    args = parse_operator_args(PROBLEM, description=__doc__)
    norm_started = time.perf_counter()
    normalizer, geometry, coordinates = prepare_deeponet_data(args.data_dir, split_max_cases(args, "train"))
    prep_timings = {"normalizer_seconds": time.perf_counter() - norm_started}
    run_deeponet(
        args, MODEL_ID, search_space(), normalizer, geometry, coordinates,
        prep_timings=prep_timings,
    )


if __name__ == "__main__":
    main()

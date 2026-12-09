"""Tune, train, and evaluate a direct DeepONet on fixed-mesh Q2D fields."""

from __future__ import annotations

from typing import Any

from ray import tune

from chem_operator.experiments import parse_operator_args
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
    normalizer, geometry, coordinates = prepare_deeponet_data(args.data_dir, args.max_cases)
    run_deeponet(args, MODEL_ID, search_space(), normalizer, geometry, coordinates)


if __name__ == "__main__":
    main()

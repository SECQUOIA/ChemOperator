"""Tune and train data-only or physics-informed PhysicsNeMo DeepONets for steady pipe flow.

The branch reads the normalized pipe constants; the trunk reads the radial
coordinate ``2 r / R - 1`` of each grid node. Training, the physics losses and
evaluation are shared with the FNOs and the POD-DeepONet (``physics_data.py``):
the physics variant adds PhysicsInformer's finite-difference momentum residual
and the centreline and wall conditions.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from physicsnemo.models.mlp.fully_connected import FullyConnected
from ray import tune
from torch import nn

from chem_operator.experiments import (
    OperatorExperiment,
    OperatorTrainer,
    TimingRecorder,
    parse_operator_args,
    reader_split,
    run_operator,
    split_max_cases,
)
from experiments.pipe_flow.common import PROBLEM
from experiments.pipe_flow.physics_data import (
    BRANCH_NAMES,
    Normalization,
    PipeCases,
    PipeProfileDataset,
    evaluate_profiles,
    fit_physics_normalization,
    load_physics_split,
    profile_trainer,
    raw_split,
)

MODEL_IDS = {"data": "physics_deeponet_data", "physics": "physics_deeponet_physics"}
PHYSICS_WEIGHT_RANGE = (1.0e-4, 1.0e-1)


class DeepONet(nn.Module):
    """PhysicsNeMo branch/trunk MLPs with a scalar DeepONet product, called with the FNO's inputs."""

    def __init__(
        self,
        *,
        width: int,
        depth: int,
        latent_width: int,
        activation: str,
    ) -> None:
        super().__init__()
        options = {
            "layer_size": width,
            "out_features": latent_width,
            "num_layers": depth,
            "activation_fn": activation,
        }
        self.branch = FullyConnected(in_features=len(BRANCH_NAMES), **options)
        self.trunk = FullyConnected(in_features=1, **options)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``[batch, constants, points]`` inputs to ``[batch, 1, points]`` velocity.

        The constants are the same at every point, so the branch reads the first.
        The grid is uniform from centreline to wall, so the trunk evaluates
        ``2 r / R - 1`` once per batch.
        """
        coordinate = torch.linspace(-1.0, 1.0, x.shape[-1], device=x.device, dtype=x.dtype)
        branch = self.branch(x[:, :, 0])
        trunk = self.trunk(coordinate[:, None])
        return torch.einsum("bl,pl->bp", branch, trunk)[:, None, :] + self.bias


def model_from_config(config: Mapping[str, Any], device: torch.device) -> DeepONet:
    return DeepONet(
        width=int(config["width"]),
        depth=int(config["depth"]),
        latent_width=int(config["latent_width"]),
        activation=str(config["activation"]),
    ).to(device)


def search_space(variant: str = "physics") -> dict[str, Any]:
    space = {
        "width": tune.choice([64, 128]),
        "depth": tune.choice([2, 3]),
        "latent_width": tune.choice([16, 32]),
        "activation": tune.choice(["gelu", "tanh"]),
        "learning_rate": tune.loguniform(1.0e-4, 3.0e-3),
        "weight_decay": tune.loguniform(1e-8, 1e-4),
        "batch_size": tune.choice([64, 128, 256]),
    }
    if variant == "data":
        space.update(pde_weight=0.0, boundary_weight=0.0)
    elif variant == "physics":
        space.update(pde_weight=tune.loguniform(*PHYSICS_WEIGHT_RANGE),
                     boundary_weight=tune.loguniform(*PHYSICS_WEIGHT_RANGE))
    else:
        raise ValueError(f"Unknown variant {variant!r}.")
    return space


def make_trainer(
    config: Mapping[str, Any], context: Any, statistics: Normalization
) -> OperatorTrainer:
    return profile_trainer(config, statistics, lambda values: model_from_config(values, context.device))


def main() -> None:
    args = parse_operator_args(PROBLEM, description=__doc__, variants=True)

    prep = TimingRecorder()
    with prep.measure("normalizer_seconds"):
        training = load_physics_split(args.data_dir, "train", split_max_cases(args, "train"))
        statistics = fit_physics_normalization(training)

    def dataset_factory(split: str, cache: bool):
        return reader_split(
            lambda: raw_split(args.data_dir, split, max_cases=split_max_cases(args, split), preload=cache),
            lambda reader: PipeProfileDataset(PipeCases(reader), statistics),
            cache=cache,
        )

    def experiment(variant: str) -> OperatorExperiment:
        return OperatorExperiment(
            model_id=MODEL_IDS[variant],
            open_split=dataset_factory,
            make_trainer=lambda config, run_context: make_trainer(config, run_context, statistics),
            search_space=search_space(variant),
            evaluate=lambda trainer, data, run_context: evaluate_profiles(
                trainer, data, run_context, statistics, args.plot_cases
            ),
            tune_metric="best_valid_normalized_relative_l2",
        )

    for variant in args.variants:
        run_operator(args, PROBLEM, experiment(variant), prep_timings=prep.timings)


if __name__ == "__main__":
    main()

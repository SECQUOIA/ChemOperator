"""PhysicsNeMo FNO for one-step transient pipe-flow rollouts.

The FNO maps one normalized radial velocity profile to the next. It reads the
same channels as the neuraloperator ``rollout_fno``: the current profile, the
normalized case constants and the Fourier time and step broadcast over the
radial grid, and ``r/R``. It is trained with the same data-only or
physics-informed losses as the rollout DeepONet.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from physicsnemo.models.fno import FNO
from ray import tune
from torch import nn

from chem_operator.experiments import (
    OperatorExperiment,
    TimingRecorder,
    parse_operator_args,
    run_operator,
    split_max_cases,
)
from experiments.pipe_flow_transient.common import (
    BRANCH_CONSTANT_NAMES,
    FIELD_NAMES,
    PROBLEM,
    ROLLOUT_FNO_CHANNELS,
    ROLLOUT_PHYSICS_WEIGHT_RANGE,
    ROLLOUT_PROTOCOL,
    ROLLOUT_TUNE_METRIC,
    make_physics_informer,
    physics_search_space,
    rollout_fno_channels,
    rollout_grid,
    rollout_physics_trainer,
    rollout_search_space,
    rollout_split_factory,
    validation_trajectories,
)
from experiments.pipe_flow_transient.common import evaluate_rollout_run as evaluate_run
from experiments.pipe_flow_transient.common import (
    fit_rollout_normalizer as fit_normalizer,
)

MODEL_IDS = {
    "data": "rollout_physics_fno_data",
    "physics": "rollout_physics_fno_physics",
}


class RolloutPhysicsFNO(nn.Module):
    """One-dimensional PhysicsNeMo FNO over the radial grid for one rollout step."""

    def __init__(self, config: Mapping[str, Any], n_radial: int):
        super().__init__()
        self.n_radial = n_radial
        self.fno = FNO(
            in_channels=ROLLOUT_FNO_CHANNELS,
            out_channels=1,
            dimension=1,
            latent_channels=int(config["latent_channels"]),
            num_fno_layers=int(config["n_layers"]),
            num_fno_modes=int(config["modes"]),
            padding=int(config.get("padding", 4)),
            decoder_layers=int(config.get("decoder_layers", 1)),
            decoder_layer_size=int(config.get("decoder_layer_size", 32)),
            # r/R is already one of the input channels.
            coord_features=False,
        )

    def forward(self, branch: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.fno(rollout_fno_channels(branch, x, self.n_radial)).squeeze(1)


def model_from_config(config: Mapping[str, Any], n_radial: int, device: torch.device) -> RolloutPhysicsFNO:
    return RolloutPhysicsFNO(config, n_radial).to(device)


def search_space(variant: str = "physics") -> dict[str, Any]:
    space = rollout_search_space()
    for key in ("width", "branch_hidden_layers", "activation"):
        space.pop(key)
    space.update({
        "modes": tune.choice([8, 16, 32]),
        "latent_channels": tune.choice([16, 32]),
        "n_layers": tune.choice([3, 4, 5]),
        "padding": tune.choice([0, 4, 8]),
        "decoder_layers": tune.choice([1, 2]),
        "decoder_layer_size": tune.choice([16, 32]),
        "target": tune.choice(["state", "delta"]),
    })
    return physics_search_space(space, variant, ROLLOUT_PHYSICS_WEIGHT_RANGE)


def make_trainer(config, context, normalizer, n_radial: int, pde_name: str,
                 radial_spacing: float, variant: str = "physics", validation=None):
    return rollout_physics_trainer(
        lambda cfg: model_from_config(cfg, n_radial, context.device), config, normalizer,
        informer=make_physics_informer(pde_name, radial_spacing, context.device),
        pde_name=pde_name, radial_spacing=radial_spacing, variant=variant,
        checkpoint_metadata={
            "normalizer": normalizer.state_dict(), "n_radial": n_radial,
            "pde_name": pde_name, "radial_spacing": radial_spacing,
            "input_fields": list(FIELD_NAMES), "constant_names": list(BRANCH_CONSTANT_NAMES),
            "branch_time_features": ["fourier_time", "fourier_step"],
            "variant": variant,
        },
        validation=validation,
    )


def main():
    args = parse_operator_args(PROBLEM, description=__doc__, variants=True)
    prep = TimingRecorder()
    with prep.measure("normalizer_seconds"):
        normalizer = fit_normalizer(args.data_dir, split_max_cases(args, "train"))
    pde_name, n_radial, radial_spacing = rollout_grid(args)
    dataset_factory = rollout_split_factory(args, normalizer, n_radial)
    validation = validation_trajectories(args, n_radial)

    def experiment(variant):
        return OperatorExperiment(
            model_id=MODEL_IDS[variant],
            open_split=dataset_factory,
            make_trainer=lambda config, context: make_trainer(
                config, context, normalizer, n_radial, pde_name=pde_name,
                radial_spacing=radial_spacing, variant=variant, validation=validation,
            ),
            search_space=search_space(variant),
            evaluate=lambda trainer, data, context: evaluate_run(
                trainer, data, context, normalizer, args.data_dir, n_radial,
                cases=args.plot_cases, max_cases=args.max_cases,
            ),
            tune_metric=ROLLOUT_TUNE_METRIC,
            protocol=ROLLOUT_PROTOCOL,
        )

    for variant in args.variants:
        run_operator(args, PROBLEM, experiment(variant), prep_timings=prep.timings)


if __name__ == "__main__":
    main()

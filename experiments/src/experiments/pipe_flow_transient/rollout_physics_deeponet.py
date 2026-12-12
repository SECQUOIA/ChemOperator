"""PhysicsNeMo DeepONet for one-step transient pipe-flow rollouts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from ray import tune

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
    ROLLOUT_PHYSICS_WEIGHT_RANGE,
    ROLLOUT_PROTOCOL,
    ROLLOUT_TUNE_METRIC,
    RolloutDeepONet,
    dataset_pde_name,
    make_physics_informer,
    physics_search_space,
    rollout_physics_trainer,
    rollout_split_factory,
    validation_trajectories,
)
from experiments.pipe_flow_transient.common import evaluate_rollout_run as evaluate_run
from experiments.pipe_flow_transient.common import (
    fit_rollout_normalizer as fit_normalizer,
)
from experiments.pipe_flow_transient.common import rollout_raw_dataset as raw_dataset

CONSTANT_NAMES = BRANCH_CONSTANT_NAMES
MODEL_IDS = {
    "data": "rollout_physics_deeponet_data",
    "physics": "rollout_physics_deeponet_physics",
}


def model_from_config(config: Mapping[str, Any], n_radial: int, device: torch.device) -> RolloutDeepONet:
    return RolloutDeepONet(config, n_radial).to(device)


def search_space(variant: str = "physics") -> dict[str, Any]:
    space = {
        "branch_width": tune.choice([64, 128]),
        "trunk_width": tune.choice([16, 32]),
        "latent_width": tune.choice([16, 32]),
        "depth": tune.choice([2, 3, 4]),
        "activation": tune.choice(["gelu", "tanh"]),
        "learning_rate": tune.loguniform(1e-4, 5e-3),
        "weight_decay": tune.loguniform(1e-8, 1e-4),
        "batch_size": tune.choice([4, 8, 16]),
        "target": tune.choice(["state", "delta"]),
    }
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
            "input_fields": list(FIELD_NAMES), "constant_names": list(CONSTANT_NAMES),
            "branch_time_features": ["fourier_time", "fourier_step"],
            "variant": variant,
        },
        validation=validation,
    )


def main():
    args = parse_operator_args(PROBLEM, description=__doc__, variants=True)
    train_cases = split_max_cases(args, "train")
    prep = TimingRecorder()
    with prep.measure("normalizer_seconds"):
        normalizer = fit_normalizer(args.data_dir, train_cases)
    # One sample per case: the PDE name and first profile match the rollout
    # windows without reading every one-step pair.
    raw = raw_dataset(args.data_dir, "train", full_trajectory=True, max_cases=train_cases)
    try:
        pde_name = dataset_pde_name(raw)
        first = raw[0]
        n_radial = first["input_fields"]["velocity"].shape[-1]
        x = first["input_coordinates"]["r"] / first["constant_inputs"]["radius"]
        if n_radial < 3 or not torch.allclose(x[1:] - x[:-1], (x[1] - x[0]).expand_as(x[1:]), rtol=1e-5, atol=1e-7):
            raise ValueError("PhysicsNeMo rollout requires at least three uniformly spaced radial nodes.")
        radial_spacing = float(x[1] - x[0])
    finally:
        raw.close()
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

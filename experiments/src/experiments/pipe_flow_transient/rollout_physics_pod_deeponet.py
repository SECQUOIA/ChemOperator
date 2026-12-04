"""PhysicsNeMo POD-DeepONet for one-step transient pipe-flow rollouts.

The branch network predicts the coefficients of a POD basis fitted on the
normalized next profiles of the training windows. It reads the same branch
features as the rollout DeepONet and is trained with the same data-only or
physics-informed losses.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
from ray import tune

from chem_operator.experiments import OperatorExperiment, parse_operator_args, run_operator, split_max_cases
from chem_operator.models import PODTransform
from experiments.pipe_flow_transient.common import (
    BRANCH_CONSTANT_NAMES,
    FIELD_NAMES,
    PHYSICS_WEIGHT_KEYS,
    PROBLEM,
    ROLLOUT_PROTOCOL,
    RolloutPODDeepONet,
    evaluate_rollout_run as evaluate_run,
    fit_rollout_normalizer as fit_normalizer,
    fit_rollout_pod,
    make_physics_informer,
    open_rollout_split,
    physics_search_space,
    physics_trainer,
    rollout_grid,
    rollout_physics_batch,
    rollout_physics_losses as physics_losses,
    rollout_split_factory,
)

MODEL_IDS = {
    "data": "rollout_physics_pod_deeponet_data",
    "physics": "rollout_physics_pod_deeponet_physics",
}


def model_from_config(config: Mapping[str, Any], n_radial: int, pod: PODTransform,
                      device: torch.device) -> RolloutPODDeepONet:
    return RolloutPODDeepONet(config, n_radial, pod).to(device)


def search_space(variant: str = "physics") -> dict[str, Any]:
    """The rollout DeepONet space without the trunk, which the POD basis replaces."""
    space = {
        "branch_width": tune.choice([64, 128]),
        "depth": tune.choice([2, 3, 4]),
        "activation": tune.choice(["gelu", "tanh"]),
        "learning_rate": tune.loguniform(1e-4, 5e-3),
        "weight_decay": tune.loguniform(1e-8, 1e-4),
        "batch_size": tune.choice([4, 8, 16]),
    }
    return physics_search_space(space, variant)


def make_trainer(config, context, normalizer, n_radial: int, pod: PODTransform, *,
                 pde_name: str, radial_spacing: float, variant: str = "physics"):
    return physics_trainer(
        lambda cfg: model_from_config(cfg, n_radial, pod, context.device), config, normalizer,
        losses=physics_losses,
        informer=make_physics_informer(pde_name, radial_spacing, context.device),
        pde_name=pde_name, radial_spacing=radial_spacing, variant=variant,
        batch_adapter=rollout_physics_batch,
        checkpoint_metadata={
            "normalizer": normalizer.state_dict(), "n_radial": n_radial,
            "pde_name": pde_name, "radial_spacing": radial_spacing,
            "input_fields": list(FIELD_NAMES), "constant_names": list(BRANCH_CONSTANT_NAMES),
            "branch_time_features": ["fourier_time", "fourier_step"],
            "variant": variant, "pod": pod.state_dict(),
        },
    )


def main():
    args = parse_operator_args(PROBLEM, description=__doc__, variants=True)
    train_cases = split_max_cases(args, "train")
    normalizer = fit_normalizer(args.data_dir, train_cases)
    pde_name, n_radial, radial_spacing = rollout_grid(args)
    pod = fit_rollout_pod(args.data_dir, normalizer, n_radial, train_cases)
    print(f"Rollout POD: {pod.n_components} components explain "
          f"{pod.cumulative_explained_variance:.6f} of the variance.")
    dataset_factory = rollout_split_factory(args, normalizer, n_radial)

    def experiment(variant):
        return OperatorExperiment(
            model_id=MODEL_IDS[variant],
            open_split=dataset_factory,
            make_trainer=lambda config, context: make_trainer(
                config, context, normalizer, n_radial, pod, pde_name=pde_name,
                radial_spacing=radial_spacing, variant=variant,
            ),
            search_space=search_space(variant),
            evaluate=lambda trainer, data, context: evaluate_run(
                trainer, data, context, normalizer, args.data_dir, n_radial,
                cases=args.plot_cases, max_cases=args.max_cases,
            ),
            tune_metric="best_valid_relative_l2",
            protocol=ROLLOUT_PROTOCOL,
        )

    for variant in args.variants:
        run_operator(args, PROBLEM, experiment(variant))


if __name__ == "__main__":
    main()

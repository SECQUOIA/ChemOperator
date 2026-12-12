"""PhysicsNeMo POD-DeepONet for one-step transient pipe-flow rollouts.

The branch network predicts the coefficients of a POD basis fitted on the
training windows' tuned ``target``: the normalized next profiles (``state``)
or the normalized one-step changes (``delta``). Both bases are fitted before
tuning and each trial uses the one for its target. It reads the same branch
features as the rollout DeepONet and is trained with the same data-only or
physics-informed losses.
"""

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
from chem_operator.models import PODTransform
from experiments.pipe_flow_transient.common import (
    BRANCH_CONSTANT_NAMES,
    FIELD_NAMES,
    PROBLEM,
    ROLLOUT_PHYSICS_WEIGHT_RANGE,
    ROLLOUT_PROTOCOL,
    ROLLOUT_TARGETS,
    ROLLOUT_TUNE_METRIC,
    RolloutPODDeepONet,
    fit_rollout_pod,
    make_physics_informer,
    physics_search_space,
    rollout_grid,
    rollout_physics_trainer,
    rollout_split_factory,
    validation_trajectories,
)
from experiments.pipe_flow_transient.common import evaluate_rollout_run as evaluate_run
from experiments.pipe_flow_transient.common import (
    fit_rollout_normalizer as fit_normalizer,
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
        "target": tune.choice(["state", "delta"]),
    }
    return physics_search_space(space, variant, ROLLOUT_PHYSICS_WEIGHT_RANGE)


def select_pod(pods: PODTransform | Mapping[str, PODTransform], config: Mapping[str, Any]) -> PODTransform:
    """Return the basis for the config's ``target``; a single basis is a state basis."""
    target = str(config.get("target", "state"))
    if isinstance(pods, PODTransform):
        if target != "state":
            raise ValueError(f"A {target!r} target needs its own POD basis.")
        return pods
    return pods[target]


def make_trainer(config, context, normalizer, n_radial: int,
                 pods: PODTransform | Mapping[str, PODTransform],
                 pde_name: str, radial_spacing: float, variant: str = "physics", validation=None):
    """``pods`` maps each target to its basis (a single basis serves ``state`` only)."""
    pod = select_pod(pods, config)
    return rollout_physics_trainer(
        lambda cfg: model_from_config(cfg, n_radial, pod, context.device), config, normalizer,
        informer=make_physics_informer(pde_name, radial_spacing, context.device),
        pde_name=pde_name, radial_spacing=radial_spacing, variant=variant,
        checkpoint_metadata={
            "normalizer": normalizer.state_dict(), "n_radial": n_radial,
            "pde_name": pde_name, "radial_spacing": radial_spacing,
            "input_fields": list(FIELD_NAMES), "constant_names": list(BRANCH_CONSTANT_NAMES),
            "branch_time_features": ["fourier_time", "fourier_step"],
            "variant": variant, "pod": pod.state_dict(),
        },
        validation=validation,
    )


def main():
    args = parse_operator_args(PROBLEM, description=__doc__, variants=True)
    train_cases = split_max_cases(args, "train")
    prep = TimingRecorder()
    with prep.measure("normalizer_seconds"):
        normalizer = fit_normalizer(args.data_dir, train_cases)
    pde_name, n_radial, radial_spacing = rollout_grid(args)
    pods = {}
    for target in ROLLOUT_TARGETS:
        with prep.measure("pod_seconds"):
            pods[target] = fit_rollout_pod(args.data_dir, normalizer, n_radial, train_cases, target=target)
        print(f"Rollout POD ({target}): {pods[target].n_components} components explain "
              f"{pods[target].cumulative_explained_variance:.6f} of the variance.")
    dataset_factory = rollout_split_factory(args, normalizer, n_radial)
    validation = validation_trajectories(args, n_radial)

    def experiment(variant):
        return OperatorExperiment(
            model_id=MODEL_IDS[variant],
            open_split=dataset_factory,
            make_trainer=lambda config, context: make_trainer(
                config, context, normalizer, n_radial, pods, pde_name=pde_name,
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

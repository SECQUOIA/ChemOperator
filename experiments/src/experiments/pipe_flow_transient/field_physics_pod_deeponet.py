"""Tune and train data-only or physics-informed PhysicsNeMo POD-DeepONets for transient pipe-flow velocity fields.

The branch reads the four normalized case constants the field FNO sees and
predicts the coefficients of a POD basis fitted on the normalized training
fields. The physics variant adds the same finite-difference momentum residual
and initial, wall and centreline losses as ``field_physics_fno``.
"""

from __future__ import annotations

import time

from typing import Any, Mapping

import torch
from ray import tune

from chem_operator.experiments import OperatorExperiment, evaluate_fields, parse_operator_args, run_operator, split_max_cases
from chem_operator.models import PODTransform
from experiments.pipe_flow_transient.common import (
    FIELD_NAMES,
    MODEL_CONSTANT_NAMES,
    PHYSICS_WEIGHT_KEYS,
    PROBLEM,
    FieldPODDeepONet,
    adapter_radial_spacing,
    dataset_pde_name,
    field_physics_losses as physics_losses,
    field_split_factory,
    fit_field_pod,
    fit_normalizer,
    make_physics_informer,
    open_field_split,
    physics_metrics,
    physics_search_space,
    physics_trainer,
)

MODEL_IDS = {
    "data": "field_physics_pod_deeponet_data",
    "physics": "field_physics_pod_deeponet_physics",
}


def model_from_config(config: Mapping[str, Any], pod: PODTransform,
                      device: torch.device) -> FieldPODDeepONet:
    return FieldPODDeepONet(config, pod).to(device)


def search_space(variant: str = "physics") -> dict[str, Any]:
    space = {
        "branch_width": tune.choice([64, 128, 256]),
        "depth": tune.choice([2, 3, 4]),
        "activation": tune.choice(["gelu", "tanh"]),
        "learning_rate": tune.loguniform(1e-4, 5e-3),
        "weight_decay": tune.loguniform(1e-8, 1e-4),
        "batch_size": tune.choice([2, 4, 8]),
    }
    return physics_search_space(space, variant)


def make_trainer(config, context, normalizer, pod: PODTransform, *, pde_name: str,
                 radial_spacing: float, variant: str = "physics"):
    return physics_trainer(
        lambda cfg: model_from_config(cfg, pod, context.device), config, normalizer,
        losses=physics_losses,
        informer=make_physics_informer(pde_name, radial_spacing, context.device),
        pde_name=pde_name, radial_spacing=radial_spacing, variant=variant,
        checkpoint_metric="normalized_relative_l2",
        checkpoint_metadata={
            "normalizer": normalizer.state_dict(), "pde_name": pde_name,
            "radial_spacing": radial_spacing,
            "input_channels": list(MODEL_CONSTANT_NAMES), "output_channels": list(FIELD_NAMES),
            "variant": variant, "pod": pod.state_dict(),
        },
    )


def main():
    args = parse_operator_args(PROBLEM, description=__doc__, variants=True)
    train_cases = split_max_cases(args, "train")
    norm_started = time.perf_counter()
    normalizer = fit_normalizer(args.data_dir, train_cases)
    prep_timings = {"normalizer_seconds": time.perf_counter() - norm_started}
    with open_field_split(args.data_dir, "train", normalizer, max_cases=train_cases) as data:
        pde_name, spacing = dataset_pde_name(data.dataset), adapter_radial_spacing(data)
    pod_started = time.perf_counter()
    pod = fit_field_pod(args.data_dir, normalizer, train_cases)
    prep_timings["pod_seconds"] = time.perf_counter() - pod_started
    print(f"Field POD: {pod.n_components} components explain "
          f"{pod.cumulative_explained_variance:.6f} of the variance.")
    dataset_factory = field_split_factory(args, normalizer)

    def experiment(variant):
        return OperatorExperiment(
            model_id=MODEL_IDS[variant],
            open_split=dataset_factory,
            make_trainer=lambda config, context: make_trainer(
                config, context, normalizer, pod, pde_name=pde_name,
                radial_spacing=spacing, variant=variant,
            ),
            search_space=search_space(variant),
            evaluate=lambda trainer, data, context: evaluate_fields(
                trainer, data, context, labels=FIELD_NAMES,
                coordinate_names=("t", "r"), cases=args.plot_cases,
                extra_metrics=physics_metrics,
            ),
            tune_metric="best_valid_normalized_relative_l2",
        )

    for variant in args.variants:
        run_operator(args, PROBLEM, experiment(variant), prep_timings=prep_timings)


if __name__ == "__main__":
    main()

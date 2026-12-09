"""Tune and train data-only or physics-informed PhysicsNeMo FNOs for transient pipe-flow velocity fields."""

from __future__ import annotations

import time
from typing import Any, Mapping
from physicsnemo.models.fno import FNO
from ray import tune
import torch
from chem_operator.experiments import OperatorExperiment, run_operator, evaluate_fields, parse_operator_args, split_max_cases
from experiments.pipe_flow_transient.common import (
    PROBLEM,
    FIELD_NAMES,
    MODEL_CONSTANT_NAMES,
    INPUT_CHANNELS,
    OUTPUT_CHANNELS,
    raw_dataset,
    dataset_pde_name,
    field_split_factory,
    open_field_split,
    fit_normalizer,
    adapter_radial_spacing,
    PHYSICS_WEIGHT_KEYS,
    field_physics_losses as physics_losses,
    make_physics_informer,
    physics_metrics,
    physics_search_space,
    physics_trainer,
)

def model_from_config(
    config: Mapping[str, Any],
    device: torch.device,
) -> FNO:
    """Construct the configured two-dimensional PhysicsNeMo FNO."""
    modes = int(config["modes"])
    return FNO(
        in_channels=len(MODEL_CONSTANT_NAMES),
        out_channels=len(FIELD_NAMES),
        dimension=2,
        latent_channels=int(config["latent_channels"]),
        num_fno_layers=int(config["n_layers"]),
        num_fno_modes=[modes, modes],
        padding=int(config.get("padding", 4)),
        decoder_layers=int(config.get("decoder_layers", 1)),
        decoder_layer_size=int(config.get("decoder_layer_size", 32)),
        coord_features=True,
    ).to(device)


def search_space(variant="physics"):
    space = {
        "modes": tune.choice([6, 8, 10]), 
        "latent_channels": tune.choice([8, 16]), 
        "n_layers": tune.choice([3, 4]), 
        "padding": tune.choice([0, 4, 8]), 
        "decoder_layers": tune.choice([1, 2]), 
        "decoder_layer_size": tune.choice([8, 16, 32]), 
        "learning_rate": tune.loguniform(1e-4, 5e-3),
        "weight_decay": tune.loguniform(1e-8, 1e-4),
        "batch_size": tune.choice([2, 4, 8])
    }
    return physics_search_space(space, variant)

MODEL_IDS = {
    "data": "field_physics_fno_data",
    "physics": "field_physics_fno_physics",
}
MODEL_ID = MODEL_IDS["physics"]

def make_trainer(config, context, normalizer, *, pde_name, radial_spacing, variant="physics"):
    return physics_trainer(
        lambda cfg: model_from_config(cfg, context.device), config, normalizer,
        losses=physics_losses,
        informer=make_physics_informer(pde_name, radial_spacing=radial_spacing, device=context.device),
        pde_name=pde_name, radial_spacing=radial_spacing, variant=variant,
        checkpoint_metric="normalized_relative_l2",
        checkpoint_metadata={"normalizer": normalizer.state_dict(), "pde_name": pde_name,
                             "radial_spacing": radial_spacing, "input_channels": list(MODEL_CONSTANT_NAMES),
                             "output_channels": list(FIELD_NAMES)},
    )


def main():
    args = parse_operator_args(PROBLEM, description=__doc__, variants=True)
    train_cases = split_max_cases(args, "train")
    prep_started = time.perf_counter()
    normalizer = fit_normalizer(args.data_dir, train_cases)
    prep_timings = {"normalizer_seconds": time.perf_counter() - prep_started}
    with open_field_split(args.data_dir, "train", normalizer, max_cases=train_cases) as data:
        pde_name, spacing = dataset_pde_name(data.dataset), adapter_radial_spacing(data)
    dataset_factory = field_split_factory(args, normalizer)

    def experiment(variant):
        return OperatorExperiment(
            model_id=MODEL_IDS[variant],
            open_split=dataset_factory,
            make_trainer=lambda config, context: make_trainer(
                config, context, normalizer, pde_name=pde_name,
                radial_spacing=spacing, variant=variant
            ),
            search_space=search_space(variant),
            evaluate=lambda trainer, data, context: evaluate_fields(
                trainer, data, context, labels=FIELD_NAMES,
                coordinate_names=("t", "r"), cases=args.plot_cases,
                extra_metrics=physics_metrics
            ),
            tune_metric="best_valid_normalized_relative_l2",
        )

    for variant in args.variants:
        run_operator(args, PROBLEM, experiment(variant), prep_timings=prep_timings)

if __name__ == "__main__":
    main()

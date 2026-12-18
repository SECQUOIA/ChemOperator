"""Tune and train data-only or physics-informed PhysicsNeMo FNOs for steady pipe flow.

The profiles, trainer, PhysicsInformer finite-difference physics losses and
evaluation are the ones the NeuralOperator ``fno.py`` uses (``physics_data.py``),
with PhysicsNeMo's one-dimensional FNO as the model. Nothing in the model enforces the centerline
and wall conditions, so the physics variant tunes both residual weights.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from physicsnemo.models.fno import FNO
from ray import tune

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

MODEL_IDS = {"data": "physics_fno_data", "physics": "physics_fno_physics"}
PHYSICS_WEIGHT_RANGE = (1.0e-4, 1.0e-1)


def model_from_config(config: Mapping[str, Any], device: torch.device) -> FNO:
    """Construct the configured one-dimensional PhysicsNeMo FNO."""
    return FNO(
        in_channels=len(BRANCH_NAMES),
        out_channels=1,
        dimension=1,
        latent_channels=int(config["latent_channels"]),
        num_fno_layers=int(config["n_layers"]),
        num_fno_modes=int(config["modes"]),
        padding=int(config["padding"]),
        decoder_layers=int(config["decoder_layers"]),
        decoder_layer_size=int(config["decoder_layer_size"]),
        coord_features=True,
    ).to(device)


def search_space(variant: str = "physics") -> dict[str, Any]:
    space = {
        "modes": tune.choice([8, 16, 32]),
        "latent_channels": tune.choice([16, 32]),
        "n_layers": tune.choice([3, 4, 5]),
        # The profile isn't periodic, so padding can matter.
        "padding": tune.choice([0, 4, 8]),
        "decoder_layers": tune.choice([1, 2]),
        "decoder_layer_size": tune.choice([16, 32]),
        "learning_rate": tune.loguniform(1e-4, 5e-3),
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

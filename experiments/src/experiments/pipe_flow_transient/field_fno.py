"""Tune and train a NeuralOperator FNO for transient pipe-flow velocity fields."""

from __future__ import annotations
import time
from typing import Any, Mapping
from neuralop.losses import LpLoss
from neuralop.models import FNO
from ray import tune
import torch
from chem_operator.experiments import OperatorTrainer, LossTerm, split_max_cases
from chem_operator.experiments import OperatorExperiment, run_operator, evaluate_fields, parse_operator_args
from experiments.pipe_flow_transient.common import (
    PROBLEM,
    FIELD_NAMES,
    CONSTANT_NAMES,
    raw_dataset,
    field_split_factory,
    fit_normalizer,
)

def model_from_config(
    config: Mapping[str, Any],
    device: torch.device,
) -> FNO:
    """Construct the configured NeuralOperator FNO."""
    modes = int(config["modes"])
    return FNO(
        n_modes=(modes, modes),
        in_channels=len(CONSTANT_NAMES),
        out_channels=len(FIELD_NAMES),
        hidden_channels=int(config["hidden_channels"]),
        n_layers=int(config["n_layers"]),
        positional_embedding="grid",
    ).to(device)

def search_space():
    return {
        "modes": tune.choice([8, 12]), 
        "hidden_channels": tune.choice([8, 16]), 
        "n_layers": 3, 
        "learning_rate": tune.loguniform(1e-4, 5e-3),
        "weight_decay": tune.loguniform(1e-8, 1e-4),
        "batch_size": tune.choice([2, 4, 8, 16, 32]),
    }

MODEL_ID = "field_fno"

def make_trainer(config, context, normalizer):
    loss = LpLoss(d=2, p=2, reduction="mean")
    return OperatorTrainer(lambda cfg: model_from_config(cfg, context.device), config,
        loss_terms=[
            LossTerm("normalized_relative_l2_loss", lambda p,t,b: loss(p,t)),
            LossTerm("normalized_relative_l2", lambda p,t,b: loss(p,t), weight=0.0),
        ],
        checkpoint_metric="normalized_relative_l2",
        metric_adapter=lambda p,t,b: (normalizer.denormalize(p, "velocity"), normalizer.denormalize(t, "velocity")),
        checkpoint_metadata={"normalizer": normalizer.state_dict(), "input_channels": list(CONSTANT_NAMES),
                             "output_channels": list(FIELD_NAMES)})

def main():
    args = parse_operator_args(PROBLEM, description=__doc__)
    prep_started = time.perf_counter()
    normalizer = fit_normalizer(args.data_dir, split_max_cases(args, "train"))
    prep_timings = {"normalizer_seconds": time.perf_counter() - prep_started}
    run_operator(args, PROBLEM, prep_timings=prep_timings, experiment=OperatorExperiment(
        model_id=MODEL_ID,
        open_split=field_split_factory(args, normalizer),
        make_trainer=lambda config, context: make_trainer(config, context, normalizer),
        search_space=search_space(),
        evaluate=lambda trainer, data, context: evaluate_fields(trainer, data, context,
            labels=FIELD_NAMES, coordinate_names=("t", "r"), cases=args.plot_cases),
        tune_metric="best_valid_normalized_relative_l2"))

if __name__ == "__main__":
    main()

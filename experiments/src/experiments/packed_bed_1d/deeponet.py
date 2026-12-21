"""Tune and train a direct DeepONet for packed-bed profiles."""

from typing import Any

from ray import tune

from chem_operator.experiments import (
    DeepONetTrainer,
    OperatorExperiment,
    TimingRecorder,
    deeponet_training_config,
    evaluate_deeponet,
    parse_operator_args,
    run_operator,
)
from experiments.packed_bed_1d.common import (
    PIN_MEMORY,
    PROBLEM,
    prepare_normalizer,
    split_factory,
)

MODEL_ID = "deeponet"


def search_space() -> dict[str, Any]:
    return {
        "loss": "relative_l2",
        "width": tune.choice([128, 256, 512]),
        "latent_width": tune.choice([16, 32, 64]),
        "branch_hidden_layers": tune.choice([2, 3, 4]),
        "trunk_hidden_layers": tune.choice([2, 3, 4]),
        "activation": tune.choice(["gelu", "tanh"]),
        "learning_rate": tune.loguniform(1e-4, 5e-3),
        "weight_decay": tune.loguniform(1e-8, 1e-4),
        "batch_size": tune.choice([16, 32, 64]),
    }


def main() -> None:
    args = parse_operator_args(PROBLEM, description=__doc__)
    prep = TimingRecorder()
    with prep.measure("normalizer_seconds"):
        normalizer = prepare_normalizer(args)

    def make_trainer(config, context):
        """Build the trainer for tuning trials and final training alike."""
        del context
        return DeepONetTrainer(
            deeponet_training_config(config),
            pin_memory=PIN_MEMORY,
            checkpoint_metadata={"normalizer": normalizer.state_dict()},
        )

    def evaluate_run(trainer, data, context):
        return evaluate_deeponet(
            trainer, data, context, normalizer=normalizer, reconstruction_cases=args.plot_cases
        )

    run_operator(args, PROBLEM, OperatorExperiment(
        model_id=MODEL_ID,
        open_split=split_factory(args, normalizer),
        make_trainer=make_trainer,
        search_space=search_space(),
        evaluate=evaluate_run,
        tune_metric="best_valid_normalized_relative_l2",
    ), prep_timings=prep.timings)


if __name__ == "__main__":
    main()

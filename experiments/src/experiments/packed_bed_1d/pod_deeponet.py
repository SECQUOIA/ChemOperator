"""Tune and train a POD-DeepONet for packed-bed profiles."""

import argparse
from functools import partial
import gc
import time
from typing import Any

from experiments.packed_bed_1d.common import (
    PIN_MEMORY,
    PROBLEM,
    adapter,
    prepare_normalizer,
    raw_dataset,
    split_factory,
)
from ray import tune

from chem_operator.experiments import (
    DeepONetTrainer,
    OperatorExperiment,
    deeponet_training_config,
    evaluate_deeponet,
    parse_operator_args,
    run_operator,
    split_max_cases,
)
from chem_operator.models import PODTransform, fit_incremental_pod_dataset
from chem_operator.normalization import ZScoreNormalizer


MODEL_ID = "pod_deeponet"
POD_VARIANCE_THRESHOLD = 0.999


def search_space(pod_components: int) -> dict[str, Any]:
    return {
        "loss": "relative_l2",
        "width": tune.choice([128, 256, 512]),
        "latent_width": pod_components,
        "branch_hidden_layers": tune.choice([2, 3, 4]),
        "trunk_hidden_layers": 0,
        "activation": tune.choice(["gelu", "tanh"]),
        "learning_rate": tune.loguniform(1e-4, 5e-3),
        "weight_decay": tune.loguniform(1e-6, 1e-4),
        "batch_size": tune.choice([16, 32, 64]),
    }


def prepare_pod(normalizer: ZScoreNormalizer, args: argparse.Namespace) -> PODTransform:
    """Fit the POD basis on the selected training cases (``--max-cases``)."""
    raw = raw_dataset(args.data_dir, "train", max_cases=split_max_cases(args, "train"))
    try:
        pod = fit_incremental_pod_dataset(
            adapter(raw, normalizer),
            variance_threshold=POD_VARIANCE_THRESHOLD,
            num_workers=getattr(args, "num_workers", 0),
        )
    finally:
        raw.close()
    gc.collect()
    return pod


def main() -> None:
    args = parse_operator_args(PROBLEM, description=__doc__)
    norm_started = time.perf_counter()
    normalizer = prepare_normalizer(args)
    normalizer_seconds = time.perf_counter() - norm_started
    pod_started = time.perf_counter()
    pod = prepare_pod(normalizer, args)
    pod_seconds = time.perf_counter() - pod_started
    prep_timings = {
        "normalizer_seconds": normalizer_seconds,
        "pod_seconds": pod_seconds,
    }

    def make_trainer(config, context):
        """Build the trainer for tuning trials and final training alike."""
        del context
        return DeepONetTrainer(
            deeponet_training_config(config),
            pod=pod,
            pin_memory=PIN_MEMORY,
            checkpoint_metadata={"normalizer": normalizer.state_dict()},
        )

    run_operator(args, PROBLEM, prep_timings=prep_timings, experiment=OperatorExperiment(
        model_id=MODEL_ID,
        open_split=split_factory(args, normalizer),
        make_trainer=make_trainer,
        search_space=search_space(pod.n_components),
        evaluate=partial(evaluate_deeponet, normalizer=normalizer, reconstruction_cases=args.plot_cases),
        tune_metric="best_valid_normalized_relative_l2",
    ))


if __name__ == "__main__":
    main()

"""Tune and train data-only or physics-informed PhysicsNeMo POD-DeepONets for steady pipe flow.

The branch reads the normalized pipe constants and predicts the coefficients of
a POD basis fitted on the normalized training profiles. Training, the physics
losses and evaluation are shared with the FNOs (``physics_data.py``), so the
physics variant adds the same PhysicsInformer finite-difference momentum
residual. Its boundary weight stays 0:
every training profile is zero at the wall with zero centerline slope, so the
POD mean and modes are too, and every reconstruction already meets both
conditions.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from ray import tune
from torch import nn
from torch.utils.data import Dataset

from chem_operator.experiments import (
    OperatorExperiment,
    OperatorTrainer,
    TimingRecorder,
    parse_operator_args,
    reader_split,
    run_operator,
    split_max_cases,
)
from chem_operator.models import (
    PhysicsNeMoPODDeepONet,
    PODTransform,
    fit_incremental_pod_dataset,
)
from experiments.pipe_flow.common import PROBLEM
from experiments.pipe_flow.physics_data import (
    BRANCH_NAMES,
    Normalization,
    PipeCases,
    PipeData,
    PipeProfileDataset,
    evaluate_profiles,
    fit_physics_normalization,
    load_physics_split,
    profile_trainer,
    raw_split,
)

MODEL_IDS = {"data": "physics_pod_deeponet_data", "physics": "physics_pod_deeponet_physics"}
POD_VARIANCE_THRESHOLD = 0.999
PHYSICS_WEIGHT_RANGE = (1.0e-4, 1.0e-1)


class PipePODDeepONet(nn.Module):
    """PhysicsNeMo POD-DeepONet over one radial profile, called with the FNO's inputs."""

    def __init__(self, config: Mapping[str, Any], pod: PODTransform) -> None:
        super().__init__()
        if len(pod.output_shape) != 2 or pod.output_shape[0] != 1:
            raise ValueError(f"POD basis must represent [1, points] profiles; got {pod.output_shape}.")
        self.deeponet = PhysicsNeMoPODDeepONet(
            len(BRANCH_NAMES), pod,
            branch_width=int(config["width"]),
            num_layers=int(config["depth"]),
            activation=str(config["activation"]),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``[batch, constants, points]`` inputs to ``[batch, 1, points]`` velocity.

        The constants are the same at every point, so the branch reads the first.
        """
        return self.deeponet(x[:, :, 0])


def model_from_config(config: Mapping[str, Any], pod: PODTransform,
                      device: torch.device) -> PipePODDeepONet:
    return PipePODDeepONet(config, pod).to(device)


def search_space(variant: str = "physics") -> dict[str, Any]:
    space = {
        "width": tune.choice([64, 128]),
        "depth": tune.choice([2, 3]),
        "activation": tune.choice(["gelu", "tanh"]),
        "learning_rate": tune.loguniform(1.0e-4, 3.0e-3),
        "weight_decay": tune.loguniform(1e-8, 1e-4),
        "batch_size": tune.choice([64, 128, 256]),
        # Every POD reconstruction already meets the centerline and wall conditions.
        "boundary_weight": 0.0,
    }
    if variant == "data":
        space["pde_weight"] = 0.0
    elif variant == "physics":
        space["pde_weight"] = tune.loguniform(*PHYSICS_WEIGHT_RANGE)
    else:
        raise ValueError(f"Unknown variant {variant!r}.")
    return space


class _ProfileTargets(Dataset):
    """Expose normalized velocity profiles as POD fitting targets."""

    def __init__(self, dataset: PipeProfileDataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"target": self.dataset[index]["y"]}


def fit_profile_pod(training: PipeData, statistics: Normalization) -> PODTransform:
    """Fit the POD basis on the normalized training profiles."""
    return fit_incremental_pod_dataset(
        _ProfileTargets(PipeProfileDataset(training, statistics)),
        variance_threshold=POD_VARIANCE_THRESHOLD,
    )


def make_trainer(config: Mapping[str, Any], context: Any, statistics: Normalization,
                 pod: PODTransform) -> OperatorTrainer:
    return profile_trainer(
        config, statistics,
        build_model=lambda values: model_from_config(values, pod, context.device),
        extra_metadata={"pod": pod.state_dict()},
    )


def main() -> None:
    args = parse_operator_args(PROBLEM, description=__doc__, variants=True)

    prep = TimingRecorder()
    with prep.measure("normalizer_seconds"):
        training = load_physics_split(args.data_dir, "train", split_max_cases(args, "train"))
        statistics = fit_physics_normalization(training)
    with prep.measure("pod_seconds"):
        pod = fit_profile_pod(training, statistics)
    print(f"Profile POD: {pod.n_components} components explain "
          f"{pod.cumulative_explained_variance:.6f} of the variance.")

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
            make_trainer=lambda config, run_context: make_trainer(config, run_context, statistics, pod),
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

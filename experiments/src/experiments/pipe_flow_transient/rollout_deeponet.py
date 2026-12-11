"""Train a data-only DeepXDE DeepONet for transient pipe-flow rollouts."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from collections.abc import Mapping

import torch
from ray import tune

from chem_operator.experiments import TimingRecorder, parse_operator_args
from chem_operator.models import make_deepxde_deeponet
from chem_operator.normalization import normalizer_from_state_dict
from experiments.pipe_flow_transient.common import (
    BRANCH_CONSTANT_NAMES,
    PROBLEM,
    RolloutDeepXDEGrid,
    RolloutTrainerBase,
    prepare_rollout_run,
    rollout_architecture,
    rollout_search_space,
    run_rollout_experiment,
    validation_trajectories,
)

MODEL_ID = "rollout_deeponet"


class RolloutDeepXDE(RolloutDeepXDEGrid):
    """Direct Cartesian DeepONet on normalized radial profiles."""

    def __init__(self, config: Mapping[str, Any], n_radial: int):
        branch_width = n_radial + len(BRANCH_CONSTANT_NAMES) + 2
        super().__init__(make_deepxde_deeponet(branch_width, 1, 1, rollout_architecture(config)), n_radial)


class RolloutDeepXDETrainer(RolloutTrainerBase):
    def __init__(self, config, normalizer, n_radial: int, validation=None):
        super().__init__(
            config, normalizer, n_radial, model_id=MODEL_ID,
            model_builder=RolloutDeepXDE, validation=validation,
        )

    @classmethod
    def from_checkpoint(cls, path: str | Path, context):
        """Restore a direct rollout from its checkpoint and run context."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        metadata = payload["metadata"]
        trainer = cls(
            payload["config"], normalizer_from_state_dict(metadata["normalizer"]),
            int(metadata["n_radial"]),
        )
        trainer.load_checkpoint(path, context)
        return trainer


def search_space() -> dict[str, Any]:
    space = rollout_search_space()
    space.update({
        "latent_width": tune.choice([16, 32]),
        "trunk_hidden_layers": tune.choice([2, 3]),
    })
    return space


def main() -> None:
    args = parse_operator_args(PROBLEM, description=__doc__)
    prep = TimingRecorder()
    with prep.measure("normalizer_seconds"):
        normalizer, n_radial = prepare_rollout_run(args)
    validation = validation_trajectories(args, n_radial)
    run_rollout_experiment(
        args, normalizer, n_radial, MODEL_ID,
        lambda config, context: RolloutDeepXDETrainer(config, normalizer, n_radial, validation=validation),
        search_space(),
        prep_timings=prep.timings,
    )


if __name__ == "__main__":
    main()

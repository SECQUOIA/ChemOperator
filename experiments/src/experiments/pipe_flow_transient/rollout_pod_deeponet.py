"""Train a data-only DeepXDE POD-DeepONet for transient pipe-flow rollouts."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from chem_operator.experiments import (
    TimingRecorder,
    parse_operator_args,
    split_max_cases,
)
from chem_operator.models import DeepXDEPODDeepONet, PODTransform
from chem_operator.normalization import normalizer_from_state_dict
from experiments.pipe_flow_transient.common import (
    BRANCH_CONSTANT_NAMES,
    PROBLEM,
    RolloutDeepXDEGrid,
    RolloutTrainerBase,
    fit_rollout_pod,
    prepare_rollout_run,
    rollout_architecture,
    rollout_search_space,
    run_rollout_experiment,
    validation_trajectories,
)

MODEL_ID = "rollout_pod_deeponet"


class PODRolloutDeepXDE(RolloutDeepXDEGrid):
    """Cartesian POD-DeepONet on normalized radial profiles."""

    def __init__(self, config: Mapping[str, Any], n_radial: int, pod: PODTransform):
        if pod.output_shape != (n_radial,):
            raise ValueError("POD basis must represent one radial profile.")
        branch_width = n_radial + len(BRANCH_CONSTANT_NAMES) + 2
        super().__init__(
            DeepXDEPODDeepONet(branch_width, pod, rollout_architecture(config)),
            n_radial,
        )


class PODRolloutDeepXDETrainer(RolloutTrainerBase):
    def __init__(self, config, normalizer, n_radial: int, pod: PODTransform, validation=None):
        self.pod = pod
        super().__init__(
            config, normalizer, n_radial, model_id=MODEL_ID,
            model_builder=lambda cfg, radial: PODRolloutDeepXDE(cfg, radial, self.pod),
            pod_metadata=pod.state_dict(), validation=validation,
        )

    def _restore_model_metadata(self, metadata: Mapping[str, Any]) -> None:
        self.pod = PODTransform.from_state_dict(metadata["pod"])

    @classmethod
    def from_checkpoint(cls, path: str | Path, context):
        """Restore a POD rollout from its checkpoint and run context."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        metadata = payload["metadata"]
        trainer = cls(
            payload["config"], normalizer_from_state_dict(metadata["normalizer"]),
            int(metadata["n_radial"]), PODTransform.from_state_dict(metadata["pod"]),
        )
        trainer.load_checkpoint(path, context)
        return trainer


def search_space(pod: PODTransform) -> dict[str, Any]:
    space = rollout_search_space()
    space.update({"latent_width": pod.n_components, "trunk_hidden_layers": 0})
    return space


def main() -> None:
    args = parse_operator_args(PROBLEM, description=__doc__)
    prep = TimingRecorder()
    with prep.measure("normalizer_seconds"):
        normalizer, n_radial = prepare_rollout_run(args)
    with prep.measure("pod_seconds"):
        pod = fit_rollout_pod(args.data_dir, normalizer, n_radial, split_max_cases(args, "train"))
    validation = validation_trajectories(args, n_radial)
    run_rollout_experiment(
        args, normalizer, n_radial, MODEL_ID,
        lambda config, context: PODRolloutDeepXDETrainer(config, normalizer, n_radial, pod,
                                                         validation=validation),
        search_space(pod),
        prep_timings=prep.timings,
    )


if __name__ == "__main__":
    main()

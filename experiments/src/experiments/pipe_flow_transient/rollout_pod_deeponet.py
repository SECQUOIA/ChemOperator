"""Train a data-only DeepXDE POD-DeepONet for transient pipe-flow rollouts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch

from chem_operator._models.deeponet import _PODOnlyDeepONet
from chem_operator.models import PODTransform, fit_incremental_pod_dataset
from chem_operator.normalization import normalizer_from_state_dict
from experiments.pipe_flow_transient.common import (
    BRANCH_CONSTANT_NAMES,
    RolloutAdapter,
    RolloutDeepXDEGrid,
    RolloutTrainerBase,
    prepare_rollout_run,
    rollout_architecture,
    rollout_raw_dataset,
    rollout_search_space,
    rollout_split_factory,
    run_rollout_experiment,
)

MODEL_ID = "pod_deeponet"
POD_VARIANCE_THRESHOLD = 0.999


class PODRolloutDeepXDE(RolloutDeepXDEGrid):
    """Cartesian POD-DeepONet on normalized radial profiles."""

    def __init__(self, config: Mapping[str, Any], n_radial: int, pod: PODTransform):
        if pod.output_shape != (n_radial,):
            raise ValueError("POD basis must represent one radial profile.")
        branch_width = n_radial + len(BRANCH_CONSTANT_NAMES) + 2
        super().__init__(
            _PODOnlyDeepONet(branch_width, pod, rollout_architecture(config)),
            n_radial,
        )


class PODRolloutDeepXDETrainer(RolloutTrainerBase):
    def __init__(self, config, normalizer, n_radial: int, pod: PODTransform):
        self.pod = pod
        super().__init__(
            config, normalizer, n_radial, model_id=MODEL_ID,
            model_builder=lambda cfg, radial: PODRolloutDeepXDE(cfg, radial, self.pod),
            pod_metadata=pod.state_dict(),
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


def fit_rollout_pod(data_dir: Path, normalizer, n_radial: int,
                    max_cases: int | None = None, *, preload: bool = False) -> PODTransform:
    """Fit the POD basis on every one-step pair of the first ``max_cases`` training trajectories."""
    raw = rollout_raw_dataset(data_dir, "train", preload=preload, max_cases=max_cases)
    try:
        return fit_incremental_pod_dataset(
            RolloutAdapter(raw, normalizer, n_radial), variance_threshold=POD_VARIANCE_THRESHOLD
        )
    finally:
        raw.close()


def search_space(pod: PODTransform) -> dict[str, Any]:
    space = rollout_search_space()
    space.update({"latent_width": pod.n_components, "trunk_hidden_layers": 0})
    return space


def main() -> None:
    args, normalizer, n_radial = prepare_rollout_run()
    dataset_factory = rollout_split_factory(args, normalizer, n_radial)
    pod = fit_rollout_pod(args.data_dir, normalizer, n_radial, args.max_cases, preload=args.cache_data)
    run_rollout_experiment(
        args, normalizer, n_radial, MODEL_ID,
        lambda config, context: PODRolloutDeepXDETrainer(config, normalizer, n_radial, pod),
        search_space(pod), dataset_factory=dataset_factory,
    )


if __name__ == "__main__":
    main()

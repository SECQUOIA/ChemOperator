"""Coupled PhysicsNeMo DeepONet reactor and FNO wall experiment."""

# pylint: disable=import-error,wrong-import-position

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from physicsnemo.models.fno import FNO
from physicsnemo.models.mlp.fully_connected import FullyConnected
from ray import tune
from torch import nn
from torch.utils.data import DataLoader

from chem_operator.experiments import (
    EvaluationOutcome,
    ForwardTimer,
    LossTerm,
    OperatorExperiment,
    OperatorTrainer,
    TimingRecorder,
    parse_operator_args,
    run_operator,
    split_max_cases,
)
from experiments.pfr_heat.common import (
    EVALUATION_BATCH_SIZE,
    EXPECTED_PDES,
    PFR_INPUTS,
    PFR_OUTPUTS,
    PROBLEM,
    WALL_CONDITIONS,
    WALL_GAS,
    WALL_OUTPUTS,
    CoupledPFRHeatMetrics,
    coupled_normalized_relative_l2,
    fit_training_normalizers,
    split_factory,
)
from experiments.pfr_heat.fno import (
    PHYSICS_TERMS,
    PHYSICS_WEIGHT_KEYS,
    InformerCache,
    evaluate_pfr_heat_reference_residuals,
    physical_predictions,
    physics_losses,
)


def wall_fno(config: Mapping[str, Any]) -> FNO:
    """Build the cylindrical-wall FNO shared by the DeepONet hybrids."""
    return FNO(
        in_channels=1 + len(WALL_CONDITIONS),
        out_channels=1,
        dimension=2,
        latent_channels=int(config["wall_latent_channels"]),
        num_fno_layers=int(config["wall_n_layers"]),
        num_fno_modes=[
            int(config["wall_modes_z"]),
            int(config["wall_modes_r"]),
        ],
        padding=int(config.get("wall_padding", 4)),
        decoder_layers=int(config.get("wall_decoder_layers", 1)),
        decoder_layer_size=int(config.get("wall_decoder_layer_size", 32)),
        coord_features=True,
    )


def couple_wall(
    wall: nn.Module,
    pfr: torch.Tensor,
    wall_conditions: torch.Tensor,
    pfr_normalizer,
    wall_normalizer,
) -> torch.Tensor:
    """Feed the predicted gas temperature into the wall FNO."""
    gas = pfr_normalizer.denormalize(pfr[:, 3], "T_gas")
    gas = wall_normalizer.normalize(gas, WALL_GAS)
    gas = gas[..., None].expand(-1, -1, wall_conditions.shape[-1])
    return wall(torch.cat((gas[:, None], wall_conditions), dim=1))


def check_inputs(
    pfr_branch: torch.Tensor, z: torch.Tensor, wall_conditions: torch.Tensor
) -> None:
    """Validate the shared hybrid input shapes."""
    if pfr_branch.ndim != 2 or pfr_branch.shape[-1] != len(PFR_INPUTS):
        raise ValueError(
            f"pfr_branch must have shape [batch, {len(PFR_INPUTS)}]."
        )
    if z.ndim != 2 or z.shape[0] != pfr_branch.shape[0]:
        raise ValueError("z must have shape [batch, n_z].")
    if (
        wall_conditions.ndim != 4
        or wall_conditions.shape[0] != pfr_branch.shape[0]
        or wall_conditions.shape[1] != len(WALL_CONDITIONS)
        or wall_conditions.shape[2] != z.shape[1]
    ):
        raise ValueError(
            "wall_conditions must have shape "
            f"[batch, {len(WALL_CONDITIONS)}, n_z, n_r]."
        )


class CoupledDeepONetFNO(nn.Module):
    """Multi-output reactor DeepONet coupled to a cylindrical-wall FNO."""

    def __init__(self, config, pfr_normalizer, wall_normalizer):
        super().__init__()
        self.pfr_normalizer = pfr_normalizer
        self.wall_normalizer = wall_normalizer
        latent_width = int(config["latent_width"])
        depth = int(config["depth"])
        activation = str(config["activation"])
        self.latent_width = latent_width
        self.branch = FullyConnected(
            in_features=len(PFR_INPUTS),
            out_features=len(PFR_OUTPUTS) * latent_width,
            layer_size=int(config["branch_width"]),
            num_layers=depth,
            activation_fn=activation,
        )
        self.trunk = FullyConnected(
            in_features=1,
            out_features=latent_width,
            layer_size=int(config["trunk_width"]),
            num_layers=depth,
            activation_fn=activation,
        )
        self.pfr_bias = nn.Parameter(torch.zeros(len(PFR_OUTPUTS)))
        self.wall = wall_fno(config)

    def forward(
        self,
        pfr_branch: torch.Tensor,
        z: torch.Tensor,
        wall_conditions: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Predict normalized reactor and wall fields for one batch."""
        check_inputs(pfr_branch, z, wall_conditions)
        branch = self.branch(pfr_branch).reshape(
            pfr_branch.shape[0], len(PFR_OUTPUTS), self.latent_width
        )
        trunk = self.trunk((2.0 * z - 1.0).unsqueeze(-1))
        pfr = torch.einsum("bcl,bzl->bcz", branch, trunk)
        pfr = pfr + self.pfr_bias[None, :, None]
        wall = couple_wall(
            self.wall, pfr, wall_conditions,
            self.pfr_normalizer, self.wall_normalizer,
        )
        return {"pfr": pfr, "wall": wall}


def model_from_config(
    config: Mapping[str, Any],
    pfr_normalizer,
    wall_normalizer,
    device: torch.device,
) -> CoupledDeepONetFNO:
    """Construct the hybrid model on the requested device."""
    return CoupledDeepONetFNO(config, pfr_normalizer, wall_normalizer).to(device)


def search_space(variant="physics") -> dict[str, Any]:
    """Return the independent DeepONet, wall-FNO, and loss search space."""
    space = {
        "branch_width": tune.choice([128, 256]),
        "trunk_width": tune.choice([128, 256]),
        "depth": tune.choice([2, 3, 4, 5]),
        "latent_width": tune.choice([16, 32]),
        "activation": tune.choice(["gelu", "tanh"]),
        "wall_modes_z": tune.choice([8, 12, 16]),
        "wall_modes_r": tune.choice([4, 6]),
        "wall_latent_channels": tune.choice([8, 16, 24]),
        "wall_n_layers": 3, # tune.choice([3, 4, 5]),
        "wall_padding": 4,
        "wall_decoder_layers": tune.choice([1, 2]),
        "wall_decoder_layer_size": tune.choice([16, 32]),
        "learning_rate": tune.loguniform(1e-4, 5e-3),
        "weight_decay": tune.loguniform(1.0e-8, 1.0e-4),
        "batch_size": tune.choice([8, 16, 32]),
    }
    if variant == "data":
        space.update({key: 0.0 for key in PHYSICS_WEIGHT_KEYS})
    elif variant == "physics":
        space.update({
            key: tune.loguniform(1.0e-4, 1.0e-1)
            for key in PHYSICS_WEIGHT_KEYS
        })
    else:
        raise ValueError(f"Unknown variant {variant!r}.")
    return space


MODEL_IDS = {
    "data": "deeponet_fno_data",
    "physics": "deeponet_fno_physics",
}
MODEL_ID = MODEL_IDS["physics"]


# pylint: disable-next=too-many-arguments
def make_trainer(
    config, context, pfr, wall, shape, variant="physics",
    build_model=None, metadata=None,
):
    """Build the end-to-end data- and physics-informed trainer.

    ``build_model(config)`` replaces the default DeepONet reactor model and
    ``metadata`` is merged into the checkpoint metadata.
    """
    config = dict(config)
    if build_model is None:
        def build_model(cfg):
            return model_from_config(cfg, pfr, wall, context.device)
    if variant == "data":
        config.update({key: 0.0 for key in PHYSICS_WEIGHT_KEYS})
    elif variant != "physics":
        raise ValueError(f"Unknown variant {variant!r}.")
    physics_active = any(
        float(config.get(key, 0.0)) > 0.0 for key in PHYSICS_WEIGHT_KEYS
    )
    cache = InformerCache(context.device)

    def adapt(batch, device, dtype):
        batch = {
            key: value.to(device=device, dtype=dtype)
            for key, value in batch.items()
        }
        inputs = (batch["pfr_branch"], batch["z"], batch["wall_conditions"])
        targets = {"pfr": batch["pfr_y"], "wall": batch["wall_y"]}
        return inputs, targets, batch

    def forward(model, inputs, batch, compute_physics=True):
        prediction = model(*inputs)
        if compute_physics and (physics_active or not model.training):
            batch["physics_losses"] = physics_losses(
                prediction, batch, pfr, wall, cache
            )
        else:
            zero = prediction["pfr"].new_zeros(())
            batch["physics_losses"] = {name: zero for name in PHYSICS_TERMS}
        return prediction

    def metric(prediction, target, _batch):
        predicted = physical_predictions(prediction, pfr, wall)
        reference = physical_predictions(target, pfr, wall)
        return tuple(
            torch.cat([value.flatten(1) for value in values], dim=1)
            for values in (predicted, reference)
        )

    terms = [
        LossTerm(
            "normalized_relative_l2_loss",
            lambda prediction, target, _batch: coupled_normalized_relative_l2(
                prediction, target
            ),
        ),
        LossTerm(
            "normalized_relative_l2",
            lambda prediction, target, _batch: coupled_normalized_relative_l2(
                prediction, target
            ),
            weight=0.0,
        ),
    ]
    for stem in PHYSICS_TERMS:
        terms.append(
            LossTerm(
                f"{stem}_loss",
                lambda _prediction, _target, batch, loss_name=stem: batch[
                    "physics_losses"
                ][loss_name],
                float(config[f"{stem}_weight"]),
                physics=True,
            )
        )

    return OperatorTrainer(
        build_model,
        config,
        batch_adapter=adapt,
        forward_adapter=forward,
        loss_terms=terms,
        metric_adapter=metric,
        checkpoint_metric="normalized_relative_l2",
        checkpoint_metadata={
            "pfr_normalizer": pfr.state_dict(),
            "wall_normalizer": wall.state_dict(),
            "shape": list(shape),
            "pdes": EXPECTED_PDES,
            "pfr_inputs": list(PFR_INPUTS),
            "pfr_outputs": list(PFR_OUTPUTS),
            "wall_conditions": list(WALL_CONDITIONS),
            "wall_outputs": list(WALL_OUTPUTS),
            "components": {
                "reactor": "PhysicsNeMo FullyConnected DeepONet",
                "wall": "PhysicsNeMo FNO",
            },
            **dict(metadata or {}),
        },
    )


# pylint: disable-next=too-many-arguments,too-many-locals,too-many-positional-arguments
def evaluate_run(trainer, data, context, pfr, wall, cases=2):
    """Evaluate physical-unit fields, residuals, and saved reconstructions."""
    metrics_acc = CoupledPFRHeatMetrics()
    stored = {
        name: []
        for name in (
            "pfr_reference",
            "pfr_prediction",
            "wall_reference",
            "wall_prediction",
            "z",
            "r",
        )
    }
    model = trainer.model.to(context.device).eval()
    timer = ForwardTimer(context.device)
    with torch.no_grad():
        for batch in DataLoader(data, batch_size=EVALUATION_BATCH_SIZE):
            prediction = timer(
                model,
                batch["pfr_branch"].to(context.device),
                batch["z"].to(context.device),
                batch["wall_conditions"].to(context.device),
            )
            predicted_physical = tuple(
                value.cpu()
                for value in physical_predictions(prediction, pfr, wall)
            )
            target_physical = physical_predictions(
                {"pfr": batch["pfr_y"], "wall": batch["wall_y"]},
                pfr,
                wall,
            )
            predicted_pfr = torch.cat(
                (predicted_physical[0], predicted_physical[1][:, None]), dim=1
            )
            target_pfr = torch.cat(
                (target_physical[0], target_physical[1][:, None]), dim=1
            )
            metrics_acc.update(
                pfr_physical_pred=predicted_pfr,
                pfr_physical_ref=target_pfr,
                wall_physical_pred=predicted_physical[2][:, None],
                wall_physical_ref=target_physical[2][:, None],
                pfr_norm_pred=prediction["pfr"].detach().cpu(),
                pfr_norm_ref=batch["pfr_y"].detach().cpu(),
                wall_norm_pred=prediction["wall"].detach().cpu(),
                wall_norm_ref=batch["wall_y"].detach().cpu(),
            )
            count = max(0, min(cases - len(stored["z"]), len(target_pfr)))
            for index in range(count):
                for key, value in (
                    ("pfr_reference", target_pfr),
                    ("pfr_prediction", predicted_pfr),
                    ("wall_reference", target_physical[2][:, None]),
                    ("wall_prediction", predicted_physical[2][:, None]),
                    ("z", batch["z"]),
                    ("r", batch["r"]),
                ):
                    stored[key].append(value[index].numpy())
    metrics = metrics_acc.compute()
    diagnostics = trainer.evaluate_losses(data, context)
    metrics.update(
        {key: value for key, value in diagnostics.items() if key.endswith("_loss")}
    )
    if all(key in metrics for key in ("species_pde_loss", "gas_energy_pde_loss", "wall_energy_pde_loss")):
        metrics["shared_pde_residual_mse"] = (
            float(metrics["species_pde_loss"])
            + float(metrics["gas_energy_pde_loss"])
            + float(metrics["wall_energy_pde_loss"])
        ) / 3.0
    if "boundary_loss" in metrics:
        metrics["shared_bc_residual_mse"] = float(metrics["boundary_loss"])
    metrics.update(
        evaluate_pfr_heat_reference_residuals(
            data, pfr, wall, context.device, batch_size=int(trainer.config["batch_size"])
        )
    )
    return EvaluationOutcome(
        metrics,
        {
            **{key: np.asarray(value) for key, value in stored.items()},
            "case_ids": np.arange(len(stored["z"])),
            "pfr_labels": np.asarray(PFR_OUTPUTS),
            "wall_labels": np.asarray(WALL_OUTPUTS),
        },
        timer.seconds,
    )


def main():
    """Tune, train, and evaluate a canonical hybrid experiment run."""
    args = parse_operator_args(PROBLEM, description=__doc__, variants=True)
    prep = TimingRecorder()
    with prep.measure("normalizer_seconds"):
        pfr, wall, shape = fit_training_normalizers(args.data_dir, split_max_cases(args, "train"))
    dataset_factory = split_factory(args, pfr, wall, shape)

    def experiment(variant):
        return OperatorExperiment(
            model_id=MODEL_IDS[variant],
            open_split=dataset_factory,
            make_trainer=lambda config, context: make_trainer(
                config, context, pfr, wall, shape, variant=variant
            ),
            search_space=search_space(variant),
            evaluate=lambda trainer, data, context: evaluate_run(
                trainer, data, context, pfr, wall, args.plot_cases
            ),
            tune_metric="best_valid_normalized_relative_l2",
        )

    for variant in args.variants:
        run_operator(args, PROBLEM, experiment(variant), prep_timings=prep.timings)


if __name__ == "__main__":
    main()

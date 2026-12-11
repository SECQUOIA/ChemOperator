"""DeepONet and POD-DeepONet built from PhysicsNeMo fully connected networks."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .pod import PODTransform


def _fully_connected(**options) -> nn.Module:
    """Build a PhysicsNeMo ``FullyConnected`` network, importing PhysicsNeMo on first use."""
    # Importing PhysicsNeMo takes several seconds, so ``chem_operator.models``
    # loads it only when one of these networks is constructed.
    from physicsnemo.models.mlp.fully_connected import FullyConnected

    return FullyConnected(**options)


class PhysicsNeMoDeepONet(nn.Module):
    """Unstacked DeepONet with PhysicsNeMo MLP branch and trunk networks.

    The branch maps ``branch_features`` inputs to ``num_outputs * latent_width``
    coefficients, split into one group of ``latent_width`` per output. The
    trunk maps ``trunk_features`` coordinates to ``latent_width`` basis values.
    Each output is the dot product of its coefficients with the trunk basis
    plus a trainable bias. Both networks have ``num_layers`` hidden layers.
    """

    def __init__(
        self,
        branch_features: int,
        trunk_features: int,
        *,
        latent_width: int,
        branch_width: int,
        trunk_width: int,
        num_layers: int,
        activation: str,
        num_outputs: int = 1,
    ) -> None:
        super().__init__()
        if min(branch_features, trunk_features, latent_width, num_outputs) < 1:
            raise ValueError("DeepONet feature, latent and output sizes must be positive.")
        self.latent_width = latent_width
        self.num_outputs = num_outputs
        self.branch = _fully_connected(
            in_features=branch_features,
            out_features=num_outputs * latent_width,
            layer_size=branch_width,
            num_layers=num_layers,
            activation_fn=activation,
        )
        self.trunk = _fully_connected(
            in_features=trunk_features,
            out_features=latent_width,
            layer_size=trunk_width,
            num_layers=num_layers,
            activation_fn=activation,
        )
        self.bias = nn.Parameter(torch.zeros(num_outputs))

    def forward(self, branch: torch.Tensor, trunk: torch.Tensor) -> torch.Tensor:
        """Evaluate every case at its trunk points.

        ``branch`` is ``[batch, branch_features]``. ``trunk`` is either
        ``[points, trunk_features]``, shared by the whole batch and evaluated
        once, or ``[batch, points, trunk_features]``, one set per case. The
        result is ``[batch, num_outputs, points]``.
        """
        if branch.ndim != 2:
            raise ValueError(
                f"Expected branch inputs [batch, features]; got {tuple(branch.shape)}."
            )
        coefficients = self.branch(branch).reshape(
            branch.shape[0], self.num_outputs, self.latent_width
        )
        basis = self.trunk(trunk)
        if trunk.ndim == 2:
            output = torch.einsum("bcl,pl->bcp", coefficients, basis)
        elif trunk.ndim == 3 and trunk.shape[0] == branch.shape[0]:
            output = torch.einsum("bcl,bpl->bcp", coefficients, basis)
        else:
            raise ValueError(
                "Expected trunk inputs [points, features] or [batch, points, features] "
                f"for a batch of {branch.shape[0]}; got {tuple(trunk.shape)}."
            )
        return output + self.bias[:, None]


class PhysicsNeMoPODDeepONet(nn.Module):
    """POD-DeepONet with a PhysicsNeMo MLP branch and a fixed POD trunk.

    The branch predicts the coefficients of a fitted :class:`PODTransform`;
    the POD mean plays the role of the output bias. The basis and mean are
    buffers, so they are saved with the model but not trained.
    """

    def __init__(
        self,
        branch_features: int,
        pod: PODTransform,
        *,
        branch_width: int,
        num_layers: int,
        activation: str,
    ) -> None:
        super().__init__()
        self.output_shape = tuple(pod.output_shape)
        self.register_buffer(
            "pod_mean", torch.tensor(np.array(pod.mean, copy=True), dtype=torch.float32)
        )
        self.register_buffer(
            "pod_basis", torch.tensor(np.array(pod.basis, copy=True), dtype=torch.float32)
        )
        self.branch = _fully_connected(
            in_features=branch_features,
            out_features=pod.n_components,
            layer_size=branch_width,
            num_layers=num_layers,
            activation_fn=activation,
        )

    @property
    def n_components(self) -> int:
        return self.pod_basis.shape[1]

    def forward(self, branch: torch.Tensor) -> torch.Tensor:
        """Map ``[batch, branch_features]`` to ``[batch, *pod.output_shape]``."""
        if branch.ndim != 2:
            raise ValueError(
                f"Expected branch inputs [batch, features]; got {tuple(branch.shape)}."
            )
        coefficients = self.branch(branch)
        states = torch.einsum("bk,dk->bd", coefficients, self.pod_basis) + self.pod_mean
        return states.reshape(branch.shape[0], *self.output_shape)

"""PhysicsNeMo DeepONet and POD-DeepONet networks."""

import subprocess
import sys

import numpy as np
import pytest
import torch

from chem_operator.models import (
    PhysicsNeMoDeepONet,
    PhysicsNeMoPODDeepONet,
    PODTransform,
)


def deeponet(**overrides):
    options = {"latent_width": 4, "branch_width": 8, "trunk_width": 6,
               "num_layers": 2, "activation": "tanh"}
    options.update(overrides)
    torch.manual_seed(0)
    return PhysicsNeMoDeepONet(3, 2, **options)


def test_shared_and_per_case_trunks_agree():
    model = deeponet()
    branch = torch.randn(5, 3)
    points = torch.rand(7, 2)
    shared = model(branch, points)
    per_case = model(branch, points.expand(5, -1, -1))
    assert shared.shape == (5, 1, 7)
    torch.testing.assert_close(shared, per_case)
    with pytest.raises(ValueError, match="trunk inputs"):
        model(branch, points.expand(4, -1, -1))


def test_outputs_use_their_own_slice_of_branch_coefficients():
    model = deeponet(num_outputs=2)
    with torch.no_grad():
        model.bias.copy_(torch.tensor([0.5, -1.0]))
    branch = torch.randn(3, 3)
    points = torch.rand(4, 2)
    coefficients = model.branch(branch).reshape(3, 2, 4)
    basis = model.trunk(points)
    expected = coefficients @ basis.T + model.bias[:, None]
    torch.testing.assert_close(model(branch, points), expected)


def test_pod_deeponet_decodes_branch_coefficients_with_the_pod():
    rng = np.random.default_rng(0)
    basis, _ = np.linalg.qr(rng.normal(size=(6, 2)))
    pod = PODTransform(
        mean=rng.normal(size=6).astype(np.float32),
        basis=basis.astype(np.float32),
        explained_variance_ratio=np.array([0.9, 0.1]),
        cumulative_explained_variance=1.0,
        output_shape=(2, 3),
    )
    torch.manual_seed(0)
    model = PhysicsNeMoPODDeepONet(3, pod, branch_width=8, num_layers=2, activation="gelu")
    branch = torch.randn(4, 3)
    prediction = model(branch)
    assert prediction.shape == (4, 2, 3)
    torch.testing.assert_close(prediction, pod.decode_tensor(model.branch(branch)))
    assert {"pod_basis", "pod_mean"} <= set(model.state_dict())
    assert all(not name.startswith("pod_") for name, _ in model.named_parameters())


def test_importing_the_models_facade_does_not_load_physicsnemo():
    code = ("import sys, chem_operator.models; "
            "assert 'physicsnemo' not in sys.modules, 'physicsnemo was imported'")
    subprocess.run([sys.executable, "-c", code], check=True)

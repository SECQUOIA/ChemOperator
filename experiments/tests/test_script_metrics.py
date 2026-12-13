"""The scripts' relative-L2 metrics keep case and field axes."""

import math

import torch
from experiments.q2d.common import relative_l2_per_case

from chem_operator.experiments import relative_l2_loss_term


def test_script_metrics_preserve_case_and_field_axes():
    # Transposed grids also exercise non-contiguous input tensors.
    target = torch.zeros(2, 2, 2, 3, dtype=torch.float64).transpose(-1, -2)
    target[:, 0] = 1.
    target[1, 0] = 10.
    prediction = target.clone()
    prediction[:, 0] -= 1.
    prediction[:, 1] = 1e-10
    cases, fields = relative_l2_per_case(prediction, target)
    torch.testing.assert_close(fields, torch.tensor([
        [1., math.sqrt(6) / 100], [0.1, math.sqrt(6) / 100],
    ], dtype=torch.float64))
    torch.testing.assert_close(cases, torch.tensor([1., 0.1], dtype=torch.float64))
    torch.testing.assert_close(relative_l2_loss_term(prediction, target, {}), cases.mean())

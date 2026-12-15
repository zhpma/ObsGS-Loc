"""Verify the compiled gsplat kernels with one synthetic Gaussian."""

import numpy as np
import pytest
import torch

from obsgs_loc.core.gaussians import Gaussians
from obsgs_loc.core.scene import Camera


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_rgb_depth_backward_and_association():
    camera = Camera(32, 32, np.array([[32, 0, 16], [0, 32, 16], [0, 0, 1]], dtype=float))
    params = {
        "means": torch.tensor([[0.0, 0.0, 2.0]]),
        "scales": torch.full((1, 3), -2.0),
        "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        "opacities": torch.tensor([3.0]),
        "sh0": torch.zeros(1, 1, 3),
        "shN": torch.empty(1, 0, 3),
    }
    model = Gaussians(params, "cuda")
    color = model.p["sh0"].requires_grad_()
    rgb, depth, alpha, _ = model.render(camera, np.eye(4))
    assert rgb.shape == (3, 32, 32)
    assert alpha[16, 16] > 0.5
    assert depth[16, 16].item() == pytest.approx(2.0, abs=1e-5)
    rgb.sum().backward()
    assert color.grad.isfinite().all() and color.grad.abs().sum() > 0

    with torch.no_grad():
        ids, weights = model.associate(camera, np.eye(4), rgb.new_tensor([[16, 16]]))
    assert ids.item() == 0 and weights.item() > 0

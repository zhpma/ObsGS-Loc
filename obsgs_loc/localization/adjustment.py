"""Joint featuremetric adjustment of a query keypoint and its reference matches."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class DenseFeatures(nn.Module):
    def __init__(self, device, weights=None):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 64, 3, padding=1)
        )
        if weights is None:
            url = "https://download.pytorch.org/models/vgg16-397923af.pth"
            state = torch.hub.load_state_dict_from_url(
                url, map_location="cpu", check_hash=True, weights_only=True
            )
        else:
            state = torch.load(Path(weights), map_location="cpu", weights_only=True)
        if "features.0.weight" in state:
            state = {k: state[f"features.{k}"] for k in self.layers.state_dict()}
        self.layers.load_state_dict(state)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[:, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[:, None, None])
        self.requires_grad_(False).eval().to(device)

    def patches(self, rgb, points):
        feature = F.normalize(self.layers(((rgb - self.mean) / self.std)[None]), dim=1)[0]
        h, w = feature.shape[-2:]
        offsets = torch.arange(-7, 8, device=rgb.device)
        x, y = points.round().long().T
        xs = (x[:, None] + offsets).clamp(0, w - 1)
        ys = (y[:, None] + offsets).clamp(0, h - 1)
        return feature.permute(1, 2, 0)[ys[:, :, None], xs[:, None, :]]


def cubic(t):
    a = t.square()
    b = a * t
    w = torch.stack(
        ((2 * a - b - t) / 2, 1 + (3 * b - 5 * a) / 2, (t + 4 * a - 3 * b) / 2, (b - a) / 2), -1
    )
    dw = torch.stack(
        (
            (4 * t - 3 * a - 1) / 2,
            (9 * a - 10 * t) / 2,
            (1 + 8 * t - 9 * a) / 2,
            (3 * a - 2 * t) / 2,
        ),
        -1,
    )
    return w, dw


def interpolate(patches, points):
    # points are expressed in their local patch coordinate system.
    n, v = points.shape[:2]
    flat = points.reshape(-1, 2)
    cell = flat.floor()
    wx, dx = cubic(flat[:, 0] - cell[:, 0])
    wy, dy = cubic(flat[:, 1] - cell[:, 1])
    offset = torch.arange(-1, 3, device=points.device)
    xs, ys = (cell.long()[:, :, None] + offset).clamp(0, 14).unbind(1)
    data = patches.flatten(0, 1)[
        torch.arange(n * v, device=points.device)[:, None, None], ys[:, :, None], xs[:, None, :]
    ]
    kernel = torch.stack(
        (wy[:, :, None] * wx[:, None], wy[:, :, None] * dx[:, None], dy[:, :, None] * wx[:, None]),
        1,
    ).flatten(2)
    value, gx, gy = torch.bmm(kernel, data.flatten(1, 2)).unbind(1)
    norm = value.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    unit = value / norm
    derivative = torch.stack((gx, gy), -1)
    derivative -= unit[..., None] * (unit[..., None] * derivative).sum(1, keepdim=True)
    return unit.reshape(n, v, -1), (derivative / norm[..., None]).reshape(n, v, -1, 2)


def adjust(patches, start, scores, camera, scale):
    """Solve ten damped Gauss–Newton steps in native image pixels."""
    n, views = start.shape[:2]
    origin = start.round() - 7
    lo = (start - 4).clamp_min(0)
    hi = torch.minimum(start + 4, start.new_tensor(camera.size - 1))
    present = scores > 0
    reg = torch.cat([torch.ones_like(scores[:, :1]), present / present.sum(1, keepdim=True)], 1)
    reg = 0.03 * 0.25**2 * scores.sum(1)[:, None, None] * reg[..., None] * scale.square()
    x = start.clone()
    damping = x.new_full((n,), 1e-3)
    active = torch.ones(n, device=x.device, dtype=torch.bool)

    def evaluate(x):
        f, j = interpolate(patches, x - origin)
        r = f[:, :1] - f[:, 1:]
        u = r.square().sum(-1) / 0.25**2
        cost = (0.25**2 * scores * torch.log1p(u)).sum(1) + 0.5 * (reg * (x - start).square()).sum(
            (1, 2)
        )
        return cost, r, j, scores / (1 + u)

    for _ in range(10):
        cost, r, deriv, weights = evaluate(x)
        jac = x.new_zeros(n, views - 1, r.shape[-1], 2 * views)
        jac[..., :2] = deriv[:, :1]
        for i in range(1, views):
            jac[:, i - 1, :, 2 * i : 2 * i + 2] = -deriv[:, i]
        jt = (jac * weights[:, :, None, None]).flatten(1, 2).transpose(1, 2)
        H = jt @ jac.flatten(1, 2) + torch.diag_embed(0.5 * reg.flatten(1))
        g = jt @ r.reshape(n, -1, 1) + (0.5 * reg * (x - start)).reshape(n, -1, 1)
        diag = H.diagonal(dim1=1, dim2=2).clamp_min(1e-6)
        delta, info = torch.linalg.solve_ex(
            H + torch.diag_embed(damping[:, None] * diag + 1e-9), -g
        )
        delta = delta.reshape_as(x)
        valid = delta.isfinite().all((1, 2)) & (info == 0)
        delta = delta.nan_to_num()
        trial = torch.maximum(
            lo, torch.minimum(hi, x + delta / delta.abs().amax((1, 2)).clamp_min(1)[:, None, None])
        )
        trial_cost = evaluate(trial)[0]
        accept = active & valid & trial_cost.isfinite() & (trial_cost <= cost)
        moved = (trial - x).abs().amax((1, 2))
        x = torch.where(accept[:, None, None], trial, x)
        damping = torch.where(accept, damping * 0.5, damping * 10).clamp(1e-6, 1e8)
        active &= ~((accept & (moved < 1e-4)) | (g.abs().amax((1, 2)) < 1e-8) | (damping >= 1e8))
        if not active.any():
            break
    return x

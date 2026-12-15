"""Photometric RGB Gaussian training from a calibrated SfM point cloud."""

import numpy as np
import torch
from gsplat.strategy import DefaultStrategy
from gsplat.strategy.ops import reset_opa
from scipy.spatial import cKDTree
from torch.nn import functional as F
from tqdm import trange

from ..core.gaussians import Gaussians
from ..core.geometry import camera_center


def initial_parameters(scene, device):
    points = sorted(scene.model.points3D.items())
    xyz = np.array([p.xyz for _, p in points], dtype=np.float32)
    if len(xyz) < 4:
        raise ValueError("RGB Gaussian training requires at least four SfM points")
    rgb = np.array([p.color for _, p in points], dtype=np.float32) / 255
    distances = cKDTree(xyz).query(xyz, k=4)[0][:, 1:]
    spacing = np.sqrt(np.maximum(np.square(distances).mean(1), 1e-7))
    n = len(xyz)
    values = dict(
        means=xyz,
        quats=np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)),
        scales=np.tile(np.log(spacing)[:, None], (1, 3)),
        opacities=np.full(n, np.log(0.1 / 0.9)),
        sh0=((rgb - 0.5) / 0.28209479177387814)[:, None],
        shN=np.zeros((n, 15, 3), np.float32),
    )
    return torch.nn.ParameterDict(
        {
            k: torch.nn.Parameter(torch.as_tensor(v, dtype=torch.float32, device=device))
            for k, v in values.items()
        }
    )


def photometric_loss(image, target, kernel):
    pair = torch.stack([image, target, image.square(), target.square(), image * target])
    avg = F.conv2d(pair, kernel, padding=5, groups=3)
    u, v, uu, vv, uv = avg
    score = (
        (2 * u * v + 0.01**2)
        * (2 * (uv - u * v) + 0.03**2)
        / ((u.square() + v.square() + 0.01**2) * (uu - u.square() + vv - v.square() + 0.03**2))
    )
    return 0.8 * F.l1_loss(image, target) + 0.2 * (1 - score.mean())


def train(scene, names, device, steps, seed, output):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    params = initial_parameters(scene, device)
    renderer = Gaussians(params, device)
    # Densification replaces entire tensors in this container.
    renderer.p = params
    centers = camera_center(np.stack([scene.pose(name) for name in names]))
    radius = max(1e-6, 1.1 * np.linalg.norm(centers - centers.mean(0), axis=1).max())
    outdoor = scene.dataset == "cambridge"
    rates = dict(
        means=(1.6e-5 if outdoor else 1.6e-4) * radius,
        quats=0.001,
        scales=0.001 if outdoor else 0.005,
        opacities=0.05,
        sh0=0.0025,
        shN=0.0025 / 20,
    )
    optimizers = {k: torch.optim.Adam([p], lr=rates[k], eps=1e-15) for k, p in params.items()}
    strategy = DefaultStrategy(grow_grad2d=0.0004 if outdoor else 0.0002)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=radius)
    axis = torch.arange(-5, 6, device=device).float()
    gauss = torch.softmax(-0.5 * (axis / 1.5).square(), dim=0)
    kernel = (gauss[:, None] * gauss[None]).expand(3, 1, 11, 11).contiguous()
    for step in trange(1, steps + 1, desc="Train RGB Gaussians"):
        idx = (step - 1) % len(names)
        if idx == 0:
            order = rng.permutation(len(names))
        frame = scene.frame(names[order[idx]])
        camera = frame.camera.capped()
        target, mask = scene.pixels(frame, device, training=True)
        pred, _, _, info = renderer.render(
            camera, scene.pose(frame.name), degree=min(step // 1000, 3)
        )
        if mask is not None:
            pred = pred * mask
        optimizers["means"].param_groups[0]["lr"] = rates["means"] * (
            1.6e-6 * radius / rates["means"]
        ) ** min(step / 30000, 1.0)
        strategy.step_pre_backward(params, optimizers, state, step, info)
        loss = photometric_loss(pred, target, kernel)
        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        strategy.step_post_backward(params, optimizers, state, step, info, packed=False)
        if step == 500:
            reset_opa(params, optimizers, state, value=0.01)
    torch.save(
        dict(
            splats={k: p.detach().cpu() for k, p in params.items()},
            step=steps,
            sh_degree=min(steps // 1000, 3),
            dataset=scene.dataset,
            scene=scene.name,
        ),
        output,
    )

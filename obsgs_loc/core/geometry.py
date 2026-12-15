"""Calibrated rays, camera centers and pinhole projection."""

import numpy as np

DEPTH_EPS = 1e-8


def bearings(K, pose, xy):
    pixels = np.column_stack((xy, np.ones(len(xy))))
    rays = np.linalg.solve(K, pixels[..., None])[..., 0]
    rays = (pose[..., :3, :3].swapaxes(-1, -2) @ rays[..., None])[..., 0]
    return rays / np.linalg.norm(rays, axis=-1, keepdims=True)


def camera_center(pose):
    return -(pose[..., :3, :3].swapaxes(-1, -2) @ pose[..., :3, 3, None])[..., 0]


def ray_fit(centers, rays, min_ratio=1e-12):
    projectors = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    normal = projectors.sum(0)
    eig = np.linalg.eigvalsh(normal)
    if eig[0] <= min_ratio * eig[-1]:
        return None
    return np.linalg.solve(normal, (projectors @ centers[..., None]).sum(0)[:, 0])


def projections(matrix, xyz):
    p = (matrix[..., :3] @ xyz[..., None])[..., 0] + matrix[..., 3]
    good = (p[..., 2] > DEPTH_EPS) & np.isfinite(p).all(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = p[..., :2] / p[..., 2, None]
    return uv, good & np.isfinite(uv).all(axis=-1)

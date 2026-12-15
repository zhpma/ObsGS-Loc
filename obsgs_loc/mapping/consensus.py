"""Select and refine a geometric consensus for one Gaussian observation pool."""

import numpy as np
from scipy.optimize import least_squares

from ..core.geometry import DEPTH_EPS, projections, ray_fit

COS_MIN_ANGLE = np.cos(np.deg2rad(0.25))


def hypotheses(centers, rays, seed):
    n = len(rays)
    total = n * (n - 1) // 2
    ranks = (
        np.arange(total)
        if total <= 512
        else np.sort(np.random.default_rng(seed).choice(total, 512, replace=False))
    )
    start = np.r_[0, np.cumsum(np.arange(n - 1, 0, -1))]
    a = np.searchsorted(start, ranks, side="right") - 1
    b = a + 1 + ranks - start[a]
    dot = (rays[a] * rays[b]).sum(1)
    good = np.abs(dot) < COS_MIN_ANGLE
    a, b, dot = a[good], b[good], dot[good]
    delta = centers[b] - centers[a]
    left, right = (delta * rays[a]).sum(1), (delta * rays[b]).sum(1)
    t = (left - dot * right) / (1 - dot**2)
    u = dot * t - right
    mid = (centers[a] + centers[b] + t[:, None] * rays[a] + u[:, None] * rays[b]) / 2
    mid = mid[(t > DEPTH_EPS) & (u > DEPTH_EPS)]
    full = ray_fit(centers, rays)
    return mid if full is None else np.vstack((mid, full))


def angular_support(rays):
    return len(rays) >= 3 and np.any(np.abs(rays @ rays.T) < COS_MIN_ANGLE)


def consensus(xy, matrices, centers, rays, seed):
    def errors(points):
        uv, valid = projections(matrices, points)
        return np.where(valid, np.linalg.norm(uv - xy, axis=-1), np.inf)

    def score(e):
        return (int((e <= 2).sum()), -np.minimum(e / 2, 1).sum())

    best_energy = np.inf
    point = None
    candidates = hypotheses(centers, rays, seed)
    for start in range(0, len(candidates), 64):
        batch = candidates[start : start + 64]
        e = errors(batch[:, None])
        energies = np.square(np.minimum(e / 2, 1)).sum(axis=1)
        for row in np.argsort(energies, kind="stable"):
            if energies[row] >= best_energy:
                break
            inliers = e[row] <= 2
            if angular_support(rays[inliers]):
                best_energy, point, support, rank = (
                    energies[row],
                    batch[row],
                    inliers,
                    score(e[row]),
                )
                break
    if point is None:
        return None

    def residual(x, cameras, pixels):
        uv, valid = projections(cameras, x)
        return np.where(valid[:, None], uv - pixels, 1000.0).ravel()

    seen = set()
    for _ in range(4):
        key = support.tobytes()
        if key in seen:
            break
        seen.add(key)

        fixed = (matrices[support], xy[support])
        q0 = np.square(residual(point, *fixed) / 2).sum()
        try:
            fit = least_squares(
                residual, point, args=fixed, max_nfev=30, ftol=1e-10, xtol=1e-10, gtol=1e-10
            )
        except (FloatingPointError, np.linalg.LinAlgError):
            break
        if not np.isfinite(fit.x).all():
            break
        e = errors(fit.x)
        energy = np.square(np.minimum(e / 2, 1)).sum()
        tol = 1e-8 * len(xy)
        # The excluded-pool constant cancels when comparing the fixed-support costs.
        if not (fit.cost / 2 <= q0 + tol and energy <= best_energy + tol):
            # Keep the last verified estimate if the numerical update fails.
            break
        next_rank = score(e)
        if next_rank <= rank:
            break
        point, support, rank, best_energy = fit.x, e <= 2, next_rank, energy
    return (point, support) if angular_support(rays[support]) else None

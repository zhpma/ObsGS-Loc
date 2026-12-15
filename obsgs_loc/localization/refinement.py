"""Build query-conditioned reference tracks and refine a fixed set of correspondences."""

import numpy as np
import torch
from lightglue import LightGlue
from scipy.linalg import expm
from scipy.optimize import least_squares

from ..core.features import interior, supported
from ..core.geometry import bearings, camera_center, projections, ray_fit
from .adjustment import DenseFeatures, adjust


def depth_scale(depth, alpha):
    keep = depth.isfinite() & (depth > 0) & (alpha >= 0.5)
    if not keep.any():
        return None
    values, order = depth[keep].sort()
    weights = alpha[keep][order].double().cumsum(0)
    return values[torch.searchsorted(weights, weights[-1] / 2)].item()


def triangulate(xy, present, poses, K, initial):
    xyz = np.empty((len(xy), 3))
    valid = np.zeros(len(xy), bool)
    centers = camera_center(poses)
    for i, obs in enumerate(present):
        if np.count_nonzero(obs) < 2:
            continue
        rays = bearings(K, poses[obs], xy[i, obs])
        point = ray_fit(centers[obs], rays)
        if point is not None:
            depths = poses[obs, 2, :3] @ point + poses[obs, 2, 3]
            if (depths > 1e-8).all() and initial[2, :3] @ point + initial[2, 3] > 1e-8:
                xyz[i], valid[i] = point, True
    return xyz, valid


def optimize_pose(pose, K, xy, xyz, depth, baseline):
    def perturbed(eta):
        a, b, c = eta[:3]
        tangent = np.zeros((4, 4))
        tangent[:3, :3] = [[0, -c, b], [c, 0, -a], [-b, a, 0]]
        tangent[:3, 3] = depth * eta[3:]
        return expm(-tangent) @ pose

    def residual(eta):
        uv, good = projections(K @ perturbed(eta)[:3], xyz)
        delta = np.where(good[:, None], (uv - xy) / 2.0, 1e3)
        sq = np.square(delta).sum(1)
        factor = np.sqrt(np.divide(np.log1p(sq), sq, out=np.ones_like(sq), where=sq > 0))
        return (delta * factor[:, None] / np.sqrt(len(xy))).ravel()

    start = np.zeros(6)
    bounds = np.repeat([np.deg2rad(2.0), 2 * baseline / depth], 3)
    try:
        fit = least_squares(
            residual,
            start,
            bounds=(-bounds, bounds),
            max_nfev=100,
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
        )
    except (FloatingPointError, np.linalg.LinAlgError):
        return pose, False
    if not fit.success or not np.isfinite(fit.x).all() or not np.isfinite(fit.cost):
        return pose, False
    result = perturbed(fit.x)
    if (
        projections(K @ result[:3], xyz)[1].all()
        and 2 * fit.cost <= np.square(residual(start)).sum() + 1e-12
    ):
        return result, True
    return pose, False


class Refiner:
    def __init__(self, device, extractor, vgg_weights=None):
        self.matcher = LightGlue(features="superpoint").eval().to(device)
        self.extractor = extractor
        self.dense = DenseFeatures(device, vgg_weights)

    @torch.inference_mode()
    def run(self, splats, pose, camera, image, query):
        geo = camera.capped()
        _, depth, alpha, _ = splats.render(geo, pose)
        z = depth_scale(depth, alpha)
        if z is None:
            return pose, "no_depth", 0
        bx, by = 16 * z / geo.K[[0, 1], [0, 1]]
        poses = np.repeat(pose[None], 4, axis=0)
        poses[:, :3, 3] -= np.array([[bx, 0, 0], [-bx, 0, 0], [0, by, 0], [0, -by, 0]])
        qxy = query["keypoints"][0]
        xy = qxy.new_zeros(len(qxy), 5, 2)
        xy[:, 0] = qxy
        scores = qxy.new_zeros(len(qxy), 4)
        images, masks = [image], []
        for j, ref_pose in enumerate(poses):
            rgb, depth, alpha, _ = splats.render(camera, ref_pose)
            valid = depth.isfinite() & (depth > 0) & (alpha >= 0.5)
            images.append(rgb)
            masks.append(interior(valid))
            ref = self.extractor.extract(rgb, geo, valid)
            if ref["keypoints"].shape[1] == 0:
                continue
            matches = self.matcher(dict(image0=query, image1=ref))
            pairs = matches["matches"][0]
            if len(pairs) >= 16:
                qid, rid = pairs.T
                xy[qid, j + 1] = ref["keypoints"][0, rid]
                scores[qid, j] = matches["scores"][0]
        available = (scores > 0).any(0)
        if not (available[:2].any() and available[2:].any()):
            return pose, "insufficient_reference_axes", 0
        candidates = (scores > 0).sum(1) >= 2
        xy, scores = xy[candidates], scores[candidates]
        present = (scores > 0).cpu().numpy()
        xyz, keep = triangulate(xy[:, 1:].cpu().double().numpy(), present, poses, geo.K, pose)
        n = int(keep.sum())
        if n < 16:
            return pose, "insufficient_tracks", n
        xyz, xy, scores, present = xyz[keep], xy[keep], scores[keep], present[keep]
        scale = xy.new_tensor(geo.size / camera.size)
        native = xy / scale
        patches = [self.dense.patches(rgb, native[:, j]) for j, rgb in enumerate(images)]
        corrected = []
        for i in range(0, n, 64):
            block = slice(i, i + 64)
            corrected.append(
                adjust(
                    torch.stack([p[block] for p in patches], 1),
                    native[block],
                    scores[block],
                    camera,
                    scale,
                )
            )
        adjusted = torch.cat(corrected)
        mask_ok = torch.ones(n, device=xy.device, dtype=torch.bool)
        for r, mask in enumerate(masks):
            mask_ok &= (scores[:, r] == 0) | supported(mask, adjusted[:, r + 1])
        after = (adjusted * scale).double().cpu().numpy()
        fitted, good = triangulate(after[:, 1:], present, poses, geo.K, pose)
        good &= mask_ok.cpu().numpy()
        query_xy = xy[:, 0].cpu().double().numpy()
        xyz[good] = fitted[good]
        query_xy[good] = after[good, 0]
        refined, ok = optimize_pose(pose, geo.K, query_xy, xyz, z, max(bx, by))
        return refined, "refined" if ok else "pose_fallback", n

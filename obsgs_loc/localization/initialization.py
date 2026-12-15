"""Descriptor ranking and PoseLib absolute pose estimation."""

import numpy as np
import poselib
import torch


@torch.inference_mode()
def initialize(features, xyz, descriptors, camera):
    xy = features["keypoints"][0].double().cpu().numpy()
    desc = features["descriptors"][0]
    if len(xy) < 4 or len(xyz) < 2:
        return None, []
    # Query chunks bound the similarity matrix, preserving exact global top-2 matches.
    matches, sims, ratios = [], [], []
    for chunk in desc.split(64):
        top = (chunk @ descriptors.T).topk(2, dim=1)
        s1, s2 = top.values.T
        ratios.append(((1 - s1).clamp_min(0) / (1 - s2).clamp_min(5e-13)).sqrt())
        matches.append(top.indices[:, 0])
        sims.append(s1)
    ids = torch.cat(matches).cpu().numpy()
    order = np.lexsort(
        (np.arange(len(xy)), torch.cat(ratios).cpu().numpy(), -torch.cat(sims).cpu().numpy())
    )
    K = camera.K
    model = dict(
        model="PINHOLE",
        width=camera.width,
        height=camera.height,
        params=[K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
    )
    options = dict(
        seed=20260812,
        min_iterations=1000,
        max_iterations=100000,
        max_reproj_error=4.0,
        success_prob=0.9999,
        progressive_sampling=True,
        max_prosac_iterations=100000,
    )
    try:
        pose, info = poselib.estimate_absolute_pose(xy[order], xyz[ids[order]], model, options, {})
    except (RuntimeError, ValueError):
        return None, []
    inliers = np.sort(order[np.asarray(info["inliers"], bool)])
    if len(inliers) < 4 or not np.isfinite(pose.Rt).all():
        return None, []
    result = np.eye(4)
    result[:3] = pose.Rt
    rotation = result[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7) or np.linalg.det(rotation) <= 0:
        return None, []
    if np.any(xyz[ids[inliers]] @ result[2, :3] + result[2, 3] <= 0):
        return None, []
    return result, inliers.tolist()

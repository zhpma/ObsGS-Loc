"""Construct one coordinate and one appearance descriptor per accepted support."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from tqdm import tqdm

from ..core.geometry import bearings, camera_center
from .consensus import consensus


@torch.inference_mode()
def collect(scene, names, splats, extractor, device, descriptor_file):
    if len(names) == 0:
        raise ValueError("Map construction requires at least one training view")
    observations, poses, intrinsics = [], [], []
    with open(descriptor_file, "wb") as store:
        for view_id, name in enumerate(tqdm(names, desc="Associate training views")):
            frame = scene.frame(name)
            image, valid = scene.pixels(frame, device)
            camera, pose = frame.camera.capped(), scene.pose(name)
            features = extractor.extract(image, camera, valid)
            xy = features["keypoints"][0]
            gid, weight = splats.associate(camera, pose, xy)
            rays = bearings(camera.K, pose, xy.cpu().double().numpy())
            usable = (gid >= 0) & (weight > 0)
            usable &= splats.in_front(
                gid.clamp_min(0), xy.new_tensor(camera_center(pose)), xy.new_tensor(rays)
            )
            indices = usable.nonzero().flatten().cpu().numpy()
            ids = gid.cpu().numpy()[indices]
            order = np.argsort(-weight.cpu().numpy()[indices], kind="stable")
            _, first = np.unique(ids[order], return_index=True)
            selected = indices[order[first]]
            pixels = xy.cpu().numpy()[selected]
            observations.append(
                np.column_stack(
                    [gid.cpu().numpy()[selected], np.full(len(selected), view_id), pixels]
                )
            )
            features["descriptors"][0][selected].cpu().float().numpy().tofile(store)
            poses.append(pose)
            intrinsics.append(camera.K)
    return np.concatenate(observations), np.stack(poses), np.stack(intrinsics)


def build_map(scene, names, splats, extractor, device, output):
    # Descriptors are read by observation ID. Group sorting need not duplicate the descriptor table in RAM.
    with TemporaryDirectory(prefix="observations-", dir=output.parent) as temp:
        store = Path(temp) / "descriptors.f32"
        obs, poses, intrinsics = collect(scene, names, splats, extractor, device, store)
        if not len(obs):
            raise ValueError("No training observations were associated with the scene model")
        features = np.memmap(store, np.float32, mode="r", shape=(len(obs), 256))
        view = obs[:, 1].astype(int)
        xy = obs[:, 2:]
        centers = camera_center(poses)
        matrices = intrinsics @ poses[:, :3]
        # Use one camera at a time for ray construction on large scene splits.
        rays = np.empty((len(obs), 3))
        stops = np.r_[0, np.cumsum(np.bincount(view, minlength=len(names)))]
        for i, (lo, hi) in enumerate(zip(stops, stops[1:])):
            rays[lo:hi] = bearings(intrinsics[i], poses[i], xy[lo:hi])
        order = np.argsort(obs[:, 0], kind="stable")
        gids, starts, counts = np.unique(obs[order, 0], return_index=True, return_counts=True)
        rows, coords, descriptors, supports = [], [], [], []
        for gid, start, count in tqdm(
            zip(gids, starts, counts), total=len(gids), desc="Fit landmarks"
        ):
            if count < 3:
                continue
            ix = order[start : start + count]
            views = view[ix]
            fit = consensus(xy[ix], matrices[views], centers[views], rays[ix], int(gid))
            if fit is None:
                continue
            xyz, keep = fit
            d = features[ix[keep]].mean(axis=0, dtype=np.float64)
            norm = np.linalg.norm(d)
            if np.isfinite(norm) and norm > 1e-12:
                rows.append(int(gid))
                coords.append(xyz)
                descriptors.append(d / norm)
                supports.append(int(keep.sum()))
    if len(rows) < 2:
        raise ValueError(
            "Too few valid landmarks; check camera calibration, training views and scene alignment"
        )
    with output.open("wb") as stream:
        np.savez(
            stream,
            xyz=np.float32(coords),
            descriptors=np.float32(descriptors),
            gaussian_ids=np.int64(rows),
            support=np.int32(supports),
            dataset=scene.dataset,
            scene=scene.name,
            rgb_model_sha256=splats.digest,
        )
    return len(rows)

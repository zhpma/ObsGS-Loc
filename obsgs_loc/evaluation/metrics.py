"""Evaluate frozen predictions against registered query poses in metric units."""

import json

import numpy as np
from scipy.spatial.transform import Rotation

from ..core.geometry import camera_center


def evaluate(scene, path, allow_subset=False):
    data = json.loads(path.read_text())
    if (data["dataset"], data["scene"]) != (scene.dataset, scene.name):
        raise ValueError("Prediction file belongs to a different scene")
    names = [row["image"] for row in data["queries"]]
    if not names or len(names) != len(set(names)) or set(names) - set(scene.query):
        raise ValueError("Invalid or duplicate query identities")
    if not allow_subset and set(names) != set(scene.query):
        raise ValueError("Incomplete query split; pass --allow-subset to evaluate a subset")
    thresholds = [(1, 1), (2, 2), (5, 5), (10, 5), (15, 5), (50, 5)]
    metrics = {
        "evaluated_queries": len(names),
        "registered_queries": len(scene.query),
        "official_queries_without_registration": len(scene.unregistered_queries),
    }
    for stage in ("initial_w2c", "final_w2c"):
        errors = []
        for row in data["queries"]:
            if row[stage] is None:
                errors.append((np.inf, np.inf))
                continue
            gt = scene.pose(row["image"])
            pose = np.array(row[stage], dtype=np.float64)
            trans = np.linalg.norm(camera_center(pose) - camera_center(gt)) * 100
            rot = np.rad2deg(Rotation.from_matrix(pose[:3, :3] @ gt[:3, :3].T).magnitude())
            errors.append((trans, rot))
        e = np.array(errors)
        estimated = np.isfinite(e).all(axis=1)
        med = np.median(e[estimated], axis=0) if estimated.any() else [np.nan, np.nan]
        metrics[stage] = dict(
            estimated=int(estimated.sum()),
            median_cm=float(med[0]) if np.isfinite(med[0]) else None,
            median_deg=float(med[1]) if np.isfinite(med[1]) else None,
            recall_percent={
                f"{cm}cm/{deg}deg": float(((e <= [cm, deg]).all(1)).mean() * 100)
                for cm, deg in thresholds
            },
        )
    return metrics

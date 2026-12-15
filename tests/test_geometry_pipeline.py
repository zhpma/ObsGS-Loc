"""Exercise mapping, initialization and pose refinement on calibrated synthetic observations."""

import json
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from obsgs_loc.core.geometry import bearings, camera_center, projections
from obsgs_loc.core.scene import Camera
from obsgs_loc.evaluation.metrics import evaluate
from obsgs_loc.localization.initialization import initialize
from obsgs_loc.localization.refinement import optimize_pose
from obsgs_loc.mapping.consensus import consensus


def test_consensus_points_localize_a_query():
    camera = Camera(640, 480, np.array([[480.0, 0.0, 320.0], [0.0, 480.0, 240.0], [0.0, 0.0, 1.0]]))
    training = np.repeat(np.eye(4)[None], 5, axis=0)
    training[:, :2, 3] = [[-0.4, 0], [0.3, -0.2], [0, 0.4], [0.5, 0.3], [-0.2, -0.5]]
    matrices = camera.K @ training[:, :3]
    centers = camera_center(training)
    points = np.random.default_rng(7).uniform([-1, -0.8, 3], [1, 0.8, 6], (16, 3))
    landmarks = []
    for gid, point in enumerate(points):
        uv, valid = projections(matrices, point)
        assert valid.all()
        uv[-1] += [60.0, -40.0]
        fit = consensus(uv, matrices, centers, bearings(camera.K, training, uv), gid)
        assert fit is not None
        xyz, support = fit
        np.testing.assert_array_equal(support, [True, True, True, True, False])
        landmarks.append(xyz)
    np.testing.assert_allclose(landmarks, points, atol=1e-7, rtol=0)

    truth = np.eye(4)
    truth[:3, :3] = Rotation.from_rotvec([0.02, -0.04, 0.01]).as_matrix()
    truth[:3, 3] = [0.03, 0.04, -0.05]
    # Query indices differ from landmark IDs, as they do for independently detected features.
    ids = np.arange(len(points))[::-1].copy()
    descriptors = torch.eye(len(points), 256)
    uv, valid = projections(camera.K @ truth[:3], points[ids])
    assert valid.all()
    features = {"keypoints": torch.from_numpy(uv)[None], "descriptors": descriptors[ids][None]}
    pose, inliers = initialize(features, np.asarray(landmarks), descriptors, camera)
    assert pose is not None
    assert inliers == list(range(len(points)))
    np.testing.assert_allclose(pose, truth, atol=1e-6, rtol=0)

    initial = pose.copy()
    initial[:2, 3] += [0.008, -0.006]
    refined, accepted = optimize_pose(initial, camera.K, uv, points[ids], depth=4.0, baseline=0.1)
    assert accepted
    np.testing.assert_allclose(refined, truth, atol=1e-6, rtol=0)


def test_failed_local_fit_keeps_the_verified_hypothesis(monkeypatch):
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, 0, 3] = [-0.2, 0, 0.2]
    K = np.diag([500.0, 500.0, 1.0])
    matrices = K @ poses[:, :3]
    point = np.array([0.1, 0.2, 4.0])
    uv, _ = projections(matrices, point)
    rays = bearings(K, poses, uv)

    def failed_fit(*args, **kwargs):
        raise np.linalg.LinAlgError("singular system")

    monkeypatch.setattr("obsgs_loc.mapping.consensus.least_squares", failed_fit)
    xyz, support = consensus(uv, matrices, camera_center(poses), rays, 0)
    np.testing.assert_allclose(xyz, point, atol=1e-9)
    assert support.all()


def test_failed_pose_counts_in_recall(tmp_path):
    scene = SimpleNamespace(
        dataset="synthetic",
        name="room",
        query=["a", "b"],
        unregistered_queries=[],
        pose=lambda name: np.eye(4),
    )
    rows = [
        {"image": "a", "initial_w2c": np.eye(4).tolist(), "final_w2c": np.eye(4).tolist()},
        {"image": "b", "initial_w2c": None, "final_w2c": None},
    ]
    poses = tmp_path / "poses.json"
    poses.write_text(json.dumps({"dataset": scene.dataset, "scene": scene.name, "queries": rows}))
    metrics = evaluate(scene, poses)
    assert metrics["evaluated_queries"] == 2
    for stage in ("initial_w2c", "final_w2c"):
        assert metrics[stage]["estimated"] == 1
        assert metrics[stage]["median_cm"] == 0
        assert metrics[stage]["recall_percent"]["1cm/1deg"] == 50

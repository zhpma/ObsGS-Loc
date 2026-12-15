"""CPU checks for the two measurement stages, without pretrained feature weights."""

import numpy as np
import torch

from obsgs_loc.core.scene import Camera
from obsgs_loc.localization.adjustment import adjust
from obsgs_loc.localization.refinement import optimize_pose, triangulate


def test_adjust_aligns_shifted_features_and_ignores_missing_matches():
    camera = Camera(640, 480, np.eye(3))
    y, x = torch.meshgrid(torch.arange(-7, 8).float(), torch.arange(-7, 8).float(), indexing="ij")
    # Two references agree on a one-pixel shift. The other two are absent.
    patches = torch.stack(
        [torch.stack((x - shift, y, torch.full_like(x, 3)), -1) for shift in (0, 1, 1, -2, 3)]
    )
    start = torch.full((1, 5, 2), 100.0)
    scores = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    corrected = adjust(patches[None], start, scores, camera, torch.ones(2))
    delta = corrected[0] - start[0]
    assert delta[0, 0] < 0
    assert (delta[1:3, 0] > 0).all()
    torch.testing.assert_close(delta[1:3, 0] - delta[0, 0], torch.ones(2), atol=0.01, rtol=0)
    torch.testing.assert_close(delta[:, 1], torch.zeros(5))
    torch.testing.assert_close(delta[3:], torch.zeros(2, 2))


def test_triangulate_requires_independent_rays_and_positive_depth():
    K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, 0, 3] = [0.1, -0.1, 0]
    xy = np.array(
        [
            [[330, 240], [310, 240], [0, 0]],  # Point at z = 5, third view absent.
            [[330, 240], [0, 0], [0, 0]],  # Only one ray.
            [[320, 240], [320, 240], [320, 240]],  # Parallel rays.
            [[310, 240], [330, 240], [0, 0]],  # Behind the references.
        ],
        dtype=float,
    )
    present = np.array([[1, 1, 0], [1, 0, 0], [1, 1, 1], [1, 1, 0]], dtype=bool)
    initial = np.eye(4)
    xyz, good = triangulate(xy, present, poses, K, initial)
    np.testing.assert_array_equal(good, [True, False, False, False])
    np.testing.assert_allclose(xyz[0], [0, 0, 5], atol=1e-9)

    initial[2, 3] = -6
    _, good = triangulate(xy[:1], present[:1], poses, K, initial)
    assert not good[0]


def test_pose_solver_numerical_failure_preserves_initial_pose(monkeypatch):
    def failed_solve(*args, **kwargs):
        raise np.linalg.LinAlgError("singular system")

    monkeypatch.setattr("obsgs_loc.localization.refinement.least_squares", failed_solve)
    pose = np.eye(4)
    result, accepted = optimize_pose(
        pose, np.eye(3), np.zeros((16, 2)), np.ones((16, 3)), depth=1.0, baseline=0.1
    )
    assert not accepted
    np.testing.assert_array_equal(result, pose)

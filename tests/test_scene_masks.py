"""Exercise the Cambridge image path with a synthetic three-channel mask file."""

import pickle

import numpy as np
import pytest
import torch
from PIL import Image

from obsgs_loc.core.scene import Camera, Frame, Scene


@pytest.mark.parametrize("encoding", ["array", "ulf_tensor_tuple"])
def test_cambridge_masks_are_applied_at_render_resolution(tmp_path, encoding):
    scene = Scene.__new__(Scene)
    scene.dataset = "cambridge"
    scene.images = tmp_path
    frame = Frame("image.png", Camera(1920, 6, np.eye(3)))
    Image.new("RGB", (1920, 6), (120, 120, 120)).save(tmp_path / frame.name)
    masks = np.ones((3, 6, 1920), dtype=np.uint8)
    # Downsampling by three samples RGB at column 1 and the nearest mask at 0.
    masks[0, :, 1] = 0
    masks[0, :, 3] = 0
    masks[1, :, 6] = 0
    masks[2, :, 9] = 0
    if encoding == "ulf_tensor_tuple":
        # ULF-Loc saves one tuple of Boolean tensors per image.
        masks = tuple(torch.from_numpy(channel).bool() for channel in masks)
    with (tmp_path / "masks.pkl").open("wb") as stream:
        pickle.dump({frame.name: masks}, stream)

    target, valid = scene.pixels(frame, "cpu", training=True)
    assert target.shape == (3, 2, 640)
    assert valid[0, :4].tolist() == [True, False, True, False]
    torch.testing.assert_close(target[0, 0, :4], torch.tensor([120 / 255, 0, 1, 0]))
    image, valid = scene.pixels(frame, "cpu")
    assert image.shape == (3, 6, 1920)
    assert not valid[:, [1, 3, 6, 9]].any()
    assert not image[:, :, [1, 3, 6, 9]].any()

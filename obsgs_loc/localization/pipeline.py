"""Localize registered queries against a frozen landmark map and RGB scene."""

import json

import numpy as np
import torch
from tqdm import tqdm

from .initialization import initialize


@torch.inference_mode()
def localize(
    scene, names, map_path, splats, sparse, output, *, device, coarse_only=False, vgg_weights=None
):
    """Write initial and final world-to-camera estimates for each requested image."""

    with np.load(map_path, allow_pickle=False) as m:
        if (str(m["dataset"]), str(m["scene"])) != (scene.dataset, scene.name):
            raise ValueError("Landmark map belongs to a different scene")
        if splats is not None and str(m["rgb_model_sha256"]) != splats.digest:
            raise ValueError(
                "Use the same Gaussian model for map construction and virtual rendering"
            )
        xyz = m["xyz"].astype(np.float64)
        descriptors = torch.as_tensor(m["descriptors"], device=device)
    if xyz.shape != (len(descriptors), 3) or descriptors.shape != (len(xyz), 256):
        raise ValueError("Malformed localization map")
    descriptors = torch.nn.functional.normalize(descriptors)
    refiner = None
    if not coarse_only:
        from .refinement import Refiner

        refiner = Refiner(device, sparse, vgg_weights)
    queries = []
    for name in tqdm(names, desc="Localize queries"):
        frame = scene.frame(name)
        image, valid = scene.pixels(frame, device)
        camera = frame.camera.capped()
        features = sparse.extract(image, camera, valid)
        initial, inliers = initialize(features, xyz, descriptors, camera)
        final, status, n = (
            initial,
            "coarse_only" if initial is not None else "initialization_failed",
            0,
        )
        if initial is not None and refiner is not None:
            final, status, n = refiner.run(splats, initial, frame.camera, image, features)
        queries.append(
            dict(
                image=name,
                initial_w2c=initial.tolist() if initial is not None else None,
                final_w2c=final.tolist() if final is not None else None,
                initial_inliers=inliers,
                transient_tracks=n,
                status=status,
            )
        )
    output.write_text(
        json.dumps(dict(dataset=scene.dataset, scene=scene.name, queries=queries), allow_nan=False)
        + "\n"
    )

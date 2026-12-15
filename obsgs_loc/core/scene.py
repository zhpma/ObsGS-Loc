"""Calibrated RGB frames in one metric world frame. Poses are world-to-camera."""

import io
import pickle
from collections import OrderedDict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pycolmap
import torch
from PIL import Image
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    K: np.ndarray

    def capped(self):
        factor = min(1.0, 640 / max(self.width, self.height))
        w, h = int(self.width * factor), int(self.height * factor)
        return Camera(w, h, np.diag([w / self.width, h / self.height, 1]) @ self.K)

    @property
    def size(self):
        return np.array([self.width, self.height])


@dataclass(frozen=True)
class Frame:
    name: str
    camera: Camera


def split_names(path):
    names = []
    for line in path.read_text().splitlines():
        cols = line.split()
        if cols and Path(cols[0]).suffix.lower() in {".jpg", ".png", ".jpeg"}:
            names.append(cols[0].replace("\\", "/"))
    if not names or len(names) != len(set(names)):
        raise ValueError(f"Empty split or duplicate frame names in {path}")
    return set(names)


class PackedMasks:
    def __getitem__(self, name):
        bits, height, width = self._masks[name]
        return np.unpackbits(bits, axis=1, count=height * width).reshape(3, height, width)


class MaskReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("utils.mask_utils", "PackedMaskStore"):
            return PackedMasks
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return lambda data: torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        array_types = {
            "numpy": {"ndarray", "dtype"},
            "numpy.core.numeric": {"_frombuffer"},
            "numpy.core.multiarray": {"_reconstruct", "scalar"},
            "torch._utils": {"_rebuild_tensor", "_rebuild_tensor_v2"},
        }
        if name in array_types.get(module.replace("numpy._core.", "numpy.core."), set()):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Unsupported mask encoding: {module}.{name}")


class Scene:
    def __init__(self, root, dataset, scene):
        parts = Path(scene).parts
        if (
            Path(scene).is_absolute()
            or ".." in parts
            or len(parts) != (2 if dataset == "12scenes" else 1)
        ):
            raise ValueError(f"Invalid {dataset} scene name: {scene}")
        base = Path(root).expanduser() / dataset
        self.dataset = dataset
        self.name = scene
        if dataset == "cambridge":
            model = base / scene
            sparse = model / "sparse/0"
            self.images = model / "processed"
            test = split_names(model / "dataset_test.txt")
            official_train = split_names(model / "dataset_train.txt")
            if official_train & test:
                raise ValueError("Train and query splits overlap")
        else:
            self.images = base / scene
            sparse = base / f"{dataset}_reference_models" / scene / "sfm_gt"
            test = split_names(sparse / "list_test.txt")
            official_train = None
        self.model = pycolmap.Reconstruction(str(sparse))
        registered_images = (self.model.images[idx] for idx in self.model.reg_image_ids())
        self.images_by_name = {im.name: im for im in registered_images}
        registered = set(self.images_by_name)
        self.train = sorted(
            registered - test if official_train is None else registered & official_train
        )
        self.query = sorted(registered & test)
        if not self.train or not self.query:
            raise ValueError("No registered train images or query images in the specified split")
        self.unregistered_queries = sorted(test - registered)

    @cached_property
    def masks(self):
        if self.dataset == "cambridge":
            with (self.images / "masks.pkl").open("rb") as stream:
                return MaskReader(stream).load()
        return None

    def frame(self, name):
        im = self.images_by_name[name]
        cal = self.model.cameras[im.camera_id]
        K = cal.calibration_matrix().copy()
        K[:2, 2] = [cal.width / 2, cal.height / 2]
        return Frame(name, Camera(cal.width, cal.height, K))

    def pose(self, name):
        transform = self.images_by_name[name].cam_from_world()
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(transform.rotation.quat).as_matrix()
        T[:3, 3] = transform.translation
        return T

    def pixels(self, frame, device, *, training=False):
        """Return RGB and a validity mask at training or native feature resolution."""
        with Image.open(self.images / frame.name) as source:
            rgb = np.array(source.convert("RGB"))
        h, w = rgb.shape[:2]
        if (w, h) != (frame.camera.width, frame.camera.height):
            raise ValueError(f"RGB and calibration size differ for {frame.name}")
        image = torch.from_numpy(rgb).to(device).permute(2, 0, 1).float() / 255
        if training:
            camera = frame.camera.capped()
            h, w = camera.height, camera.width
            if image.shape[-2:] != (h, w):
                image = torch.nn.functional.interpolate(
                    image[None], (h, w), mode="bilinear", align_corners=False
                )[0]
        if self.masks is None:
            return image, None
        masks = torch.as_tensor(np.asarray(self.masks[frame.name]), device=device)
        if masks.shape[-2:] != (h, w):
            masks = torch.nn.functional.interpolate(masks[:, None].float(), (h, w), mode="nearest")[
                :, 0
            ]
        keep_object, keep_sky, keep_border = masks.bool()
        valid = keep_object & keep_border
        image[:, ~keep_sky] = float(training)
        image *= valid
        return image, valid if training else valid & keep_sky

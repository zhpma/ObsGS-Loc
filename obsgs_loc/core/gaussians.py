"""RGB+expected-depth rendering and alpha-compositing contributor queries."""

import hashlib
from math import isqrt
from pathlib import Path

import gsplat
import numpy as np
import torch
from plyfile import PlyData


def model_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ply_parameters(path):
    vertices = PlyData.read(path)["vertex"].data

    def columns(names):
        return torch.from_numpy(
            np.column_stack([vertices[name] for name in names]).astype("float32")
        )

    def numbered(prefix):
        names = [n for n in vertices.dtype.names if n.startswith(prefix)]
        return sorted(names, key=lambda n: int(n[len(prefix) :]))

    dc = columns(numbered("f_dc_"))[:, None]
    rest = numbered("f_rest_")
    sh = columns(rest).reshape(len(dc), 3, -1).transpose(1, 2) if rest else dc[:, :0]
    return dict(
        means=columns("xyz"),
        quats=columns(numbered("rot_")),
        scales=columns(numbered("scale_")),
        opacities=columns(["opacity"])[:, 0],
        sh0=dc,
        shN=sh,
    )


class Gaussians:
    def __init__(self, params, device):
        self.p = {
            k: params[k].to(device=device, dtype=torch.float32).contiguous()
            for k in ("means", "scales", "quats", "opacities", "sh0", "shN")
        }
        n = len(self.p["means"])
        expected = dict(means=(n, 3), quats=(n, 4), scales=(n, 3), opacities=(n,), sh0=(n, 1, 3))
        if not n or any(tuple(self.p[k].shape) != shape for k, shape in expected.items()):
            raise ValueError("Invalid Gaussian parameter dimensions")
        if (self.p["quats"].norm(dim=-1) <= 1e-12).any():
            raise ValueError("Gaussian rotations require nonzero quaternions")
        rest = self.p["shN"]
        if (
            rest.ndim != 3
            or rest.shape[::2] != (n, 3)
            or not all(t.isfinite().all() for t in self.p.values())
        ):
            raise ValueError("Invalid spherical harmonics or nonfinite Gaussian parameters")
        self.degree = isqrt(1 + rest.shape[1]) - 1
        if (self.degree + 1) ** 2 != rest.shape[1] + 1:
            raise ValueError("Invalid number of spherical harmonic coefficients")

    @classmethod
    def load(cls, path, device):
        path = Path(path)
        if path.suffix == ".ply":
            model = cls(ply_parameters(path), device)
        else:
            payload = torch.load(path, map_location="cpu", weights_only=True)
            model = cls(payload["splats"], device)
            degree = int(payload.get("sh_degree", model.degree))
            if not 0 <= degree <= model.degree:
                raise ValueError("Active SH degree exceeds the available coefficients")
            model.degree = degree
        model.digest = model_digest(path)
        return model

    def render(self, camera, pose, *, degree=None):
        p = self.p
        xyz = p["means"]
        rgbd, alpha, info = gsplat.rasterization(
            means=xyz,
            quats=p["quats"],
            scales=p["scales"].exp(),
            opacities=p["opacities"].sigmoid(),
            colors=torch.cat([p["sh0"], p["shN"]], dim=1),
            sh_degree=self.degree if degree is None else degree,
            viewmats=xyz.new_tensor(pose)[None],
            Ks=xyz.new_tensor(camera.K)[None],
            width=camera.width,
            height=camera.height,
            packed=False,
            near_plane=0.01,
            far_plane=10000.0,
            backgrounds=xyz.new_ones(1, 3),
            render_mode="RGB+ED",
            rasterize_mode="antialiased",
        )
        return (
            rgbd[0, :, :, :3].permute(2, 0, 1).clamp(0, 1),
            rgbd[0, :, :, 3],
            alpha[0, :, :, 0],
            info,
        )

    def associate(self, camera, pose, xy):
        info = self.render(camera, pose)[3]
        ids, weights = gsplat.rasterize_top_contributing_gaussian_ids(
            info["means2d"],
            info["conics"],
            info["opacities"],
            info["isect_offsets"],
            info["flatten_ids"],
            camera.width,
            camera.height,
            info["tile_size"],
            3,
        )
        x, y = (xy + 0.5).floor().long().T
        ix, iy = x.clamp(0, camera.width - 1), y.clamp(0, camera.height - 1)
        weight, choice = weights[0, iy, ix].max(dim=1)
        gid = ids[0, iy, ix].gather(1, choice[:, None]).flatten().long()
        return gid, weight

    def in_front(self, gids, center, rays):
        # Test the sign of the ray parameter at maximum Gaussian density.
        from gsplat.utils import normalized_quat_to_rotmat

        p = self.p
        basis = normalized_quat_to_rotmat(torch.nn.functional.normalize(p["quats"][gids]))
        direction = (basis.transpose(1, 2) @ rays[:, :, None]).squeeze(-1)
        delta = (basis.transpose(1, 2) @ (p["means"][gids] - center)[:, :, None]).squeeze(-1)
        scales = p["scales"][gids].exp().clamp_min(1e-8)
        a, b = direction / scales, delta / scales
        den = a.square().sum(1)
        distance = (a * b).sum(1) / den.clamp_min(1e-20)
        return torch.isfinite(distance) & (den > 1e-20) & (distance > 0)

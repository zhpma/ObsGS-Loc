"""Command line for training, mapping, query localization and evaluation."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .core.scene import Scene


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


@contextmanager
def output_file(path):
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, prefix="." + path.stem + "-", suffix=path.suffix, delete=False
    ) as fp:
        temp = Path(fp.name)
    try:
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def sample(names, limit):
    if limit is None or limit >= len(names):
        return names
    return [names[i] for i in np.linspace(0, len(names) - 1, limit, dtype=int)]


def parser():
    main = argparse.ArgumentParser(prog="obsloc", description=__doc__)
    sub = main.add_subparsers(dest="action", required=True)
    for action, help_text in [
        ("train", "Fit a photometric RGB scene"),
        ("map", "Build persistent landmarks"),
        ("localize", "Estimate query poses"),
        ("evaluate", "Score a saved prediction file"),
    ]:
        p = sub.add_parser(action, help=help_text)
        p.add_argument(
            "--data", required=True, type=Path, help="Root of the prepared benchmark datasets"
        )
        p.add_argument("--dataset", required=True, choices=("7scenes", "12scenes", "cambridge"))
        p.add_argument("--scene", required=True, help="Scene name, e.g. chess or apt1/kitchen")
        if action == "evaluate":
            p.add_argument("--predictions", type=Path, required=True)
            p.add_argument("--allow-subset", action="store_true")
            continue
        p.add_argument("--device", default="cuda:0")
        p.add_argument("--output", type=Path, required=True)
        p.add_argument(
            "--limit",
            type=positive,
            help="Evenly sample at most this many frames of the active split",
        )
        if action == "train":
            p.add_argument("--steps", type=positive, default=30000)
            p.add_argument("--seed", type=int, default=0)
        else:
            p.add_argument("--gaussians", type=Path, required=action == "map")
        if action == "localize":
            p.add_argument("--map", type=Path, required=True)
            p.add_argument("--coarse-only", action="store_true")
            p.add_argument(
                "--vgg-weights",
                type=Path,
                help="External ImageNet VGG16 or shallow-layer state dictionary",
            )
    return main


def main():
    command = parser()
    args = command.parse_args()
    if args.action == "localize" and not args.coarse_only and args.gaussians is None:
        command.error("Full localization requires --gaussians")
    if args.action == "train" and args.output.suffix != ".pt":
        command.error("Use a .pt output path for the trained RGB model")
    if hasattr(args, "output"):
        inputs = [getattr(args, key, None) for key in ("gaussians", "map", "vgg_weights")]
        if any(path is not None and path.resolve() == args.output.resolve() for path in inputs):
            command.error("The output path would overwrite an input file")
    scene = Scene(args.data, args.dataset, args.scene)
    if args.action == "evaluate":
        from .evaluation.metrics import evaluate

        print(json.dumps(evaluate(scene, args.predictions, args.allow_subset), indent=2))
        return
    if torch.device(args.device).type != "cuda" or not torch.cuda.is_available():
        command.error("This pipeline requires a CUDA device")
    names = sample(scene.query if args.action == "localize" else scene.train, args.limit)
    with output_file(args.output) as output:
        if args.action == "train":
            from .training.rgb import train

            train(scene, names, args.device, args.steps, args.seed, output)
        else:
            from .core.features import SparseFeatures
            from .core.gaussians import Gaussians

            sparse = SparseFeatures(args.device)
            splats = Gaussians.load(args.gaussians, args.device) if args.gaussians else None
            if args.action == "map":
                from .mapping.landmarks import build_map

                n = build_map(scene, names, splats, sparse, args.device, output)
                print(f"Built {n} persistent landmarks from {len(names)} training views")
            else:
                from .localization.pipeline import localize

                localize(
                    scene,
                    names,
                    args.map,
                    splats,
                    sparse,
                    output,
                    device=args.device,
                    coarse_only=args.coarse_only,
                    vgg_weights=args.vgg_weights,
                )
    print(args.output)


if __name__ == "__main__":
    main()

"""Run benchmark scenes serially. Print one JSON report to stdout."""

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

SCENES = {
    "7scenes": ("chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs"),
    "12scenes": (
        "apt1/kitchen",
        "apt1/living",
        "apt2/bed",
        "apt2/kitchen",
        "apt2/living",
        "apt2/luke",
        "office1/gates362",
        "office1/gates381",
        "office1/lounge",
        "office1/manolis",
        "office2/5a",
        "office2/5b",
    ),
    "cambridge": ("GreatCourt", "KingsCollege", "OldHospital", "ShopFacade", "StMarysChurch"),
}
STAGES = ("train", "map", "localize", "evaluate")


def run_scene(args, name):
    directory = args.runs.expanduser() / args.dataset / name
    rgb = directory / "rgb.pt"
    landmarks = directory / "landmarks.npz"
    poses = directory / "poses.json"
    common = ["--data", args.data, "--dataset", args.dataset, "--scene", name]
    commands = {
        "train": ["--output", rgb],
        "map": ["--gaussians", rgb, "--output", landmarks],
        "localize": ["--gaussians", rgb, "--map", landmarks, "--output", poses],
        "evaluate": ["--predictions", poses],
    }
    if args.vgg_weights:
        commands["localize"].extend(["--vgg-weights", args.vgg_weights])

    # Separate processes release GPU resources between stages and scenes.
    for stage in STAGES[STAGES.index(args.start_at) :]:
        print(f"[{args.dataset}/{name}] {stage}", file=sys.stderr, flush=True)
        command = [sys.executable, "-m", "obsgs_loc", stage, *common, *commands[stage]]
        if stage == "evaluate":
            return json.loads(subprocess.check_output(command, text=True))
        subprocess.run([*command, "--device", args.device], stdout=sys.stderr, check=True)


def scene_mean(results, stage):
    rows = [metrics[stage] for metrics in results.values()]
    mean = {}
    for key in ("median_cm", "median_deg"):
        values = [row[key] for row in rows]
        # A scene with no estimated poses has undefined medians.
        mean[key] = None if None in values else statistics.fmean(values)
    mean["recall_percent"] = {
        key: statistics.fmean(row["recall_percent"][key] for row in rows)
        for key in rows[0]["recall_percent"]
    }
    return mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dataset", choices=SCENES, required=True)
    parser.add_argument("--runs", type=Path, required=True, help="Parent of dataset/scene outputs")
    parser.add_argument("--scenes", nargs="+", help="Only run the named scenes from this dataset")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--vgg-weights", type=Path)
    parser.add_argument(
        "--start-at",
        choices=STAGES,
        default="train",
        help="Run this stage and every later stage, replacing their outputs",
    )
    args = parser.parse_args()
    names = args.scenes or SCENES[args.dataset]
    if len(names) != len(set(names)) or set(names) - set(SCENES[args.dataset]):
        parser.error("Choose distinct scenes from " + ", ".join(SCENES[args.dataset]))

    results = {name: run_scene(args, name) for name in names}
    report = {
        "dataset": args.dataset,
        "scene_count": len(results),
        "evaluated_queries": sum(row["evaluated_queries"] for row in results.values()),
        "scene_mean": {stage: scene_mean(results, stage) for stage in ("initial_w2c", "final_w2c")},
        "scenes": results,
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

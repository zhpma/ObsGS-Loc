"""Exercise the serial evaluation command without GPU stages or real data."""

import json
import runpy
import subprocess
import sys
from pathlib import Path


def test_evaluation_weights_scenes_equally(monkeypatch, tmp_path, capsys):
    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark.py"
    calls = []

    def evaluate(command, *, text):
        assert command[:4] == [sys.executable, "-m", "obsgs_loc", "evaluate"]
        scene = command[command.index("--scene") + 1]
        calls.append(scene)
        assert command[-1] == tmp_path / "7scenes" / scene / "poses.json"
        count = 1 if scene == "heads" else 3
        result = {
            "median_cm": count,
            "median_deg": count / 10,
            "recall_percent": {"1cm/1deg": 100 if scene == "heads" else 0},
        }
        return json.dumps({"evaluated_queries": count, "initial_w2c": result, "final_w2c": result})

    monkeypatch.setattr(subprocess, "check_output", evaluate)
    args = ["--data", str(tmp_path), "--dataset", "7scenes", "--runs", str(tmp_path)]
    args += ["--scenes", "heads", "chess", "--start-at", "evaluate"]
    monkeypatch.setattr(sys, "argv", [str(script), *args])
    runpy.run_path(str(script), run_name="__main__")
    report = json.loads(capsys.readouterr().out)
    assert calls == ["heads", "chess"]
    assert report["evaluated_queries"] == 4
    assert report["scene_count"] == 2
    for stage in ("initial_w2c", "final_w2c"):
        mean = report["scene_mean"][stage]
        assert mean["median_cm"] == 2
        assert mean["median_deg"] == 0.2
        assert mean["recall_percent"]["1cm/1deg"] == 50

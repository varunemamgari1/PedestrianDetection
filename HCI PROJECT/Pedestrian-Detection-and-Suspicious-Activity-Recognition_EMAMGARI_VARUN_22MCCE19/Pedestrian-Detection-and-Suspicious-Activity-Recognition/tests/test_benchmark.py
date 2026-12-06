"""benchmark.py runs end to end and reports latency for all three detectors."""
import json
import os
import subprocess
import sys

import pytest

from conftest import ROOT, STAND_INS


@pytest.mark.slow
def test_benchmark_script(bus_path):
    cmd = [sys.executable, os.path.join(ROOT, "benchmark.py"), bus_path, "--runs", "1"]
    if STAND_INS:
        cmd.append("--random-init")
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout[r.stdout.index("{"):])
    assert out["size"] == [1080, 810]
    for name in ("YOLOv8n", "SSD300-VGG16", "Faster R-CNN R50-FPN"):
        assert out[name]["mean_ms"] > 0 and out[name]["fps"] > 0 and out[name]["params_M"] > 1
    assert out["YOLOv8n"]["mean_ms"] < out["Faster R-CNN R50-FPN"]["mean_ms"]

"""Measure CPU inference latency of the three detectors on one image.

python benchmark.py path/to/image.jpg --runs 10

If pretrained SSD / Faster R-CNN weights cannot be downloaded, pass --random-init to time the
architecture-identical networks with untrained weights. Forward-pass cost depends on the
architecture, not the weight values, so this gives a fair latency comparison - but those
networks produce meaningless detections, so use it for timing only.
"""
import argparse
import json
import statistics
import time

import numpy as np
import torch
import torchvision
from PIL import Image


def time_fn(fn, runs, warmup=2):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1000)
    return {"mean_ms": round(statistics.mean(ts), 1), "std_ms": round(statistics.pstdev(ts), 1),
            "min_ms": round(min(ts), 1), "fps": round(1000 / statistics.mean(ts), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image"); ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--random-init", action="store_true")
    a = ap.parse_args()
    img = np.array(Image.open(a.image).convert("RGB"))
    tensor = torchvision.transforms.functional.to_tensor(img).unsqueeze(0)
    w = None if a.random_init else "DEFAULT"
    kw = {"weights_backbone": None} if a.random_init else {}

    from ultralytics import YOLO
    yolo = YOLO("yolov8n.pt")
    ssd = torchvision.models.detection.ssd300_vgg16(weights=w, **kw).eval()
    frcnn = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=w, **kw).eval()
    out = {"image": a.image, "size": list(img.shape[:2]), "threads": torch.get_num_threads(),
           "random_init_ssd_frcnn": a.random_init}
    out["YOLOv8n"] = time_fn(lambda: yolo(img, verbose=False), a.runs)
    with torch.no_grad():
        out["SSD300-VGG16"] = time_fn(lambda: ssd(tensor), a.runs)
        out["Faster R-CNN R50-FPN"] = time_fn(lambda: frcnn(tensor), a.runs)
    for name, m in [("SSD300-VGG16", ssd), ("Faster R-CNN R50-FPN", frcnn)]:
        out[name]["params_M"] = round(sum(p.numel() for p in m.parameters()) / 1e6, 1)
    out["YOLOv8n"]["params_M"] = round(sum(p.numel() for p in yolo.model.parameters()) / 1e6, 1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

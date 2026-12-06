# Results of the run on 1 December 2026

Machine: Intel Xeon CPU @ 2.10 GHz, 2 cores, no GPU, Python 3.13, PyTorch 2.15.0, Ultralytics 8.4.224.

| File | Produced by | Content |
| --- | --- | --- |
| `pytest_final.log` | `python -m pytest -v` (clean copy of this folder) | 254 passed, 1 skipped in 105 s |
| `benchmark_bus.json` | `python benchmark.py bus.jpg --runs 10` | Latency of YOLOv8n, SSD300, Faster R-CNN |
| `three_models_on_video_frames.json` | `detection.compare_models` on 6 keyframes of `samples/vtest.avi` | People counted and latency per model |
| `vtest_tracking_report_stride1.json` | `detection.analyze_loitering('samples/vtest.avi', 10, 0.15, 0.4, 1)` | 36 tracked identities, 5 loitering events, timeline |
| `tracking_speed_experiments.json` | frame-stride, speed-validation and frame-rate experiments | Tables 7.3 and 7.4 of the report |

Manual people count on the six keyframes (6.6, 19.8, 33.1, 46.3, 59.6, 72.8 s): 6, 7, 6, 4, 6, 7 (36 in total).

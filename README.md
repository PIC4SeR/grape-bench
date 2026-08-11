# grape-bench

![grape-bench cover](docs/assets/cover.png)

A bench for **detecting and tracking vineyard grape bunches through their ripeness
stages** — from green, through veraison, to fully grown and harvest-ready — in video
walked or driven through a vineyard row. Under the hood it's a YOLO instance
segmentation + multi-object tracking pipeline: fine-tune YOLO-seg to segment and
classify grape bunches by ripeness stage, run and compare trackers (ByteTrack vs
BoT-SORT) to follow individual bunches across frames, score them (HOTA / MOTA / IDF1),
and produce mask overlays, annotated tracking videos, and comparison charts. The
per-bunch identity tracking is what turns a single frame's ripeness read into
something useful over a whole row: counting bunches once instead of every frame they
appear in, and watching individual bunches progress toward harvest.

Full developer-facing contract — directory layout, artifact schemas, module
contracts, naming conventions — lives in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.
This file is just the quickstart.

## Install

Inside the devcontainer (`osrf/ros:jazzy-desktop-full` + CUDA), or any machine with
Python 3.12 and a working `git`:

```bash
bash scripts/setup_env.sh   # creates .venv, installs segtrack editable, registers the Jupyter kernel
source .venv/bin/activate
```

The devcontainer runs this automatically via `postCreateCommand` (see
`scripts/postcreate.sh`). The venv is built with `--system-site-packages` so ROS's
system OpenCV stays importable — see ARCHITECTURE.md §9 before changing that.

Two environment variables matter, both optional:

| Variable | Default | What |
|---|---|---|
| `PT_DATA_ROOT` | `/media/data/giorgio-audrito` | dataset root that `configs/data/*.yaml` paths resolve against |
| `PT_RUNS_ROOT` | `<repo>/runs` | where all generated artifacts land |

## Dataset

Labels are YOLO-seg polygons, one class per ripeness stage — see
`configs/data/vineyard_seg.yaml`:

| id | class | meaning |
|---|---|---|
| 0 | `green` | unripe, still growing |
| 1 | `veraison` | color change under way, not yet harvest-ready |
| 2 | `ripe` | full growth, ready to be harvested |

Class ids are always resolved from this config, never hardcoded (see
ARCHITECTURE.md §4.1) — add or rename stages there and everything downstream
(training, artifacts, overlays, figures) picks it up.

## Quickstart

```bash
# 1. Train (long job — launch detached)
scripts/tmux_run.sh train_baseline \
  python scripts/train_seg.py \
    --config configs/train/yolo11s_seg_baseline.yaml \
    --data   configs/data/vineyard_seg.yaml \
    --set epochs=200 --set imgsz=1024

# 2. Track (the only step that re-runs the model on video)
python scripts/run_tracking.py \
  --weights runs/train/yolo11s_vineyard_baseline/weights/best.pt \
  --source  /path/to/video.mp4 \
  --tracker configs/track/bytetrack.yaml \
  --name    yolo11s_vineyard_baseline_bytetrack_conf25 \
  --sequence run1_2026_03_27_cam0

# 3. Score against ground truth (GPU-free, seconds)
python scripts/eval_tracking.py \
  --gt    runs/gt/run1_2026_03_27_cam0 \
  --track runs/track/yolo11s_vineyard_baseline_bytetrack_conf25/run1_2026_03_27_cam0 \
  --name  bytetrack_vs_botsort_v1

# 4. Render an annotated video (GPU-free)
python scripts/render_video.py \
  --run runs/track/yolo11s_vineyard_baseline_bytetrack_conf25/run1_2026_03_27_cam0 \
  --source /path/to/video.mp4 \
  --out runs/figures/run1_2026_03_27_cam0_annotated.mp4
```

Everything above is a thin CLI over `src/segtrack/`; the same calls are available from
Python for interactive work — see `notebooks/`.

## Notebooks

```bash
jupyter lab   # pick the "segtrack (.venv)" kernel
```

| Notebook | What |
|---|---|
| `00_dataset_inspection.ipynb` | dataset peeking: counts, mask-area stats, visual spot check |
| `01_training_review.ipynb` | loss/metric curves across training runs |
| `02_overlay_tuning.ipynb` | iterate on mask overlay style before a full render |
| `03_tracking_results.ipynb` | ground-truth-free proxy diagnostics + track Gantt |
| `04_benchmark_report.ipynb` | tracker comparison charts, publication-ready figures |

Notebooks are committed with `nbstripout` installed (`setup_env.sh` does this), so
outputs never enter diffs. Figures are exported to `runs/figures/`.

## Tests

```bash
pytest
```

Smoke tests run against tiny fixtures in `tests/fixtures/` — no dataset, GPU, or model
weights required (CVAT round-trip, RLE round-trip, artifact round-trip, overlay
rendering).

## Adding things

Adding a tracker, a dataset, a metric, a plot, or a GT format never touches existing
library code — see ARCHITECTURE.md §8 for the exact recipe for each.

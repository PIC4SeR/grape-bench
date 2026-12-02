# grape-bench

![grape-bench cover](docs/assets/cover.png)

**[Project page](https://audritogiorgio.github.io/GRAPE/)** ·
[Reproduce the paper](docs/REPRODUCING.md) ·
[Architecture](docs/ARCHITECTURE.md)

A bench for **detecting and tracking vineyard grape bunches** in video walked or
driven through a vineyard row. Under the hood it's a YOLO instance segmentation +
multi-object tracking pipeline: fine-tune YOLO-seg to segment grape bunches, run and
compare trackers (ByteTrack vs BoT-SORT) to follow individual bunches across frames,
score them (HOTA / MOTA / IDF1), and produce mask overlays, annotated tracking videos,
and comparison charts. The per-bunch identity tracking is what turns a single frame's
detections into something useful over a whole row: counting bunches once instead of
every frame they appear in.

Full developer-facing contract — directory layout, artifact schemas, module
contracts, naming conventions — lives in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.
This file is just the quickstart.

## Reproduce the paper

This repository contains the code behind the Technical Validation of *GRAPE: A
multi-season vineyard image dataset for grape cluster detection and tracking*
(Tables 5–7). Dataset overview, figures and downloads are on the
**[GRAPE project page](https://audritogiorgio.github.io/GRAPE/)**.

<p align="center">
  <img src="docs/assets/vineyard_layout.png" width="720"
       alt="Vineyard layout: GRAPE-Seg covers row 2, split into train (60 %), val (20 %) and test (20 %) along the row; GRAPE-Track uses five short sections, four in row 10 (train 1–3, val 4) and one in row 2 (test 5)">
</p>
<p align="center"><em>Where each dataset was recorded in the vineyard, and how
the recordings are split for training, validation and testing (Fig. 3 of the paper).</em></p>

On a Linux machine with an NVIDIA GPU and [pixi](https://pixi.sh):

```bash
pixi run -e gpu fetch       # GRAPE-Track + GRAPE-Seg from Zenodo -> data/
pixi run -e gpu reproduce   # train, track, score -> runs/paper/report.md
```

The report lists each reproduced number next to the paper's. To check your
setup on CPU in a few minutes first, run `pixi run smoke`. Steps, options,
the encoded protocol, its assumptions and known data issues are described in
**[docs/REPRODUCING.md](docs/REPRODUCING.md)**.

| Dataset | Zenodo |
|---|---|
| GRAPE-Track (detection + tracking) | [10.5281/zenodo.22960111](https://doi.org/10.5281/zenodo.22960111) |
| GRAPE-Seg (instance segmentation) | [10.5281/zenodo.22960131](https://doi.org/10.5281/zenodo.22960131) |
| GRAPE-Bag (ROS 2 bags; not needed here) | [10.5281/zenodo.22957213](https://doi.org/10.5281/zenodo.22957213) |

## Demo

Tracking in action — output of `scripts/run_tracking.py` rendered with
`scripts/render_video.py` (step 4 of the [Quickstart](#quickstart) below):

<p align="center">
  <img src="docs/assets/track_row02_07_28_s1.gif" width="320" alt="Tracking demo">
</p>

## Install

With [pixi](https://pixi.sh) (recommended), nothing else is needed. The
environments are pinned in `pixi.lock`:

```bash
pixi run test              # CPU environment: tests, data preparation, scoring
pixi run -e gpu <task>     # GPU environment (CUDA 13): training and inference
pixi shell -e gpu          # a shell with the GPU environment active
```

Alternatively, inside the devcontainer (`osrf/ros:jazzy-desktop-full` + CUDA):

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
| `PT_DATA_ROOT` | `<repo>/data` | dataset root that `configs/data/*.yaml` paths resolve against |
| `PT_RUNS_ROOT` | `<repo>/runs` | where all generated artifacts land |

## Dataset

Labels are YOLO-seg polygons, a single class covering any grape bunch — see
`configs/data/vineyard_seg.yaml`:

| id | class | meaning |
|---|---|---|
| 0 | `grape` | any grape bunch, regardless of ripeness |

The class id is always resolved from this config, never hardcoded (see
ARCHITECTURE.md §4.1).

## Quickstart

```bash
# 1. Train (long job — launch detached)
scripts/tmux_run.sh train_baseline \
  python scripts/train_seg.py \
    --config configs/train/yolo11n_seg_baseline.yaml \
    --data   configs/data/vineyard_seg.yaml \
    --set epochs=200 --set imgsz=1024

# 2. Track (the only step that re-runs the model on video)
python scripts/run_tracking.py \
  --weights runs/train/yolo11n_2026_grape_seg2/weights/best.pt \
  --source  /path/to/video.mp4 \
  --tracker configs/track/bytetrack.yaml \
  --name    yolo11n_2026_grape_seg2_bytetrack_conf25 \
  --sequence run1_2026_03_27_cam0

# 3. Score against ground truth (GPU-free, seconds)
python scripts/eval_tracking.py \
  --gt    runs/gt/run1_2026_03_27_cam0 \
  --track runs/track/yolo11n_2026_grape_seg2_bytetrack_conf25/run1_2026_03_27_cam0 \
  --name  bytetrack_vs_botsort_v1

# 4. Render an annotated video (GPU-free)
python scripts/render_video.py \
  --run runs/track/yolo11n_2026_grape_seg2_bytetrack_conf25/run1_2026_03_27_cam0 \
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
pixi run test   # or `pytest` inside the devcontainer venv
```

Tests run against tiny fixtures and synthetic data — no dataset, GPU, or model
weights required (CVAT parsing, GRAPE-Track frame mapping and label conversion,
TrackEval scoring, RLE and artifact round-trips, overlay rendering).

## Adding things

Adding a tracker, a dataset, a metric, a plot, or a GT format never touches existing
library code — see ARCHITECTURE.md §8 for the exact recipe for each.

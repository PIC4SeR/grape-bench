# Architecture — YOLO Segmentation & Tracking Bench

Developer-facing contract for this repository. `README.md` is the user quickstart; **this** file is what implementation work is written against. Keep it in sync as code lands, and update the [Status](#10-status) table with every merged component.

---

## 1. Purpose & scope

A bench for **YOLO instance segmentation + multi-object tracking**:

- retrain / fine-tune YOLO-seg models on a labeled dataset,
- run and compare trackers (**ByteTrack** vs **BoT-SORT**) on video,
- score them quantitatively (**HOTA / MOTA / IDF1**, boxes primary, mask-IoU secondary),
- produce publication-quality output: mask overlays on images, annotated tracking videos, comparison charts.

### The two working modes

| | Long jobs | Short / visual work |
|---|---|---|
| **What** | training, full-video inference, parameter sweeps | dataset peeking, overlay tuning, results analysis, benchmark reports |
| **Where** | `scripts/*.py`, launched detached under `tmux` | `notebooks/*.ipynb` |
| **Why** | survives disconnects, config-driven, no interactive state, reproducible from a single command | fast iteration, immediate visual feedback, narrative structure |

Both modes call **the same library** in `src/segtrack/`. This is the rule the whole design rests on:

> Logic lives in `src/segtrack/`. `scripts/` are thin CLI wrappers. Notebooks are thin interactive wrappers. Anything worth doing twice belongs in the library.

A notebook that grows real logic is a bug: move it into `src/segtrack/` and import it back.

### Non-goals

- No experiment-tracking service (no W&B / MLflow). Ultralytics' `results.csv` + TensorBoard + tidy CSVs are enough.
- No Hydra. Plain YAML + `--set key=value` overrides.
- No dataset creation/annotation tooling — labels are produced externally (CVAT) and consumed here.
- No datasets or weights committed to git.

---

## 2. Directory map

```
/home/pt_loc/
├── .devcontainer/           # container definition (ROS2 jazzy + CUDA + mounts)
├── configs/                 # all tunable inputs, versioned, no secrets, no absolute paths
│   ├── data/                # Ultralytics data.yaml files (dataset root + class names)
│   ├── train/               # one YAML per training recipe
│   ├── track/               # one YAML per tracker configuration
│   ├── sweep/               # parameter grids for sweep runs
│   └── paper/               # the GRAPE paper's protocol, recipes and reported numbers
├── src/segtrack/            # THE library — all logic lives here
│   ├── paths.py             # the only module allowed to know absolute paths
│   ├── config.py            # YAML load / override / dump
│   ├── data/                # dataset + annotation format I/O
│   ├── train/               # training wrappers
│   ├── track/               # inference + artifact writing
│   ├── eval/                # metrics computation
│   ├── viz/                 # figures, overlays, videos
│   ├── paper/               # reproduction of the paper's Tables 5-7
│   └── utils/               # logging, seeding, video I/O
├── scripts/                 # thin CLIs; argparse -> load_config -> call library
├── notebooks/               # numbered, section-headed, import from segtrack
├── tests/                   # smoke tests on tiny committed fixtures
├── docs/ARCHITECTURE.md     # this file
├── docs/REPRODUCING.md      # how to reproduce the paper
├── data/                    # datasets (PT_DATA_ROOT default) — gitignored
├── runs/                    # ALL generated artifacts — gitignored
├── pixi.toml, pixi.lock     # pinned CPU and GPU environments
├── pyproject.toml           # package metadata; `pip install -e .`
├── requirements.txt
└── README.md
```

### What must never happen

| Rule | Rationale |
|---|---|
| No logic in `scripts/` beyond arg parsing and one library call | scripts and notebooks must not diverge |
| No logic in notebooks beyond composition and display | notebooks are not reviewable or testable |
| No absolute path outside `paths.py` | the repo must move between machines/containers |
| No writes outside `runs/` (except deliberate config edits) | keeps the working tree clean and diffable |
| No dataset / `*.pt` / video committed | repo stays small; data lives on the data volume |
| Nothing downstream of tracking re-runs inference | see §3 |

---

## 3. Data flow

```
  configs/data/*.yaml                    configs/train/*.yaml
          │                                      │
          ▼                                      ▼
   labeled dataset  ──────────────────►  scripts/train_seg.py
   (YOLO-seg, off-repo)                          │
                                                 ▼
                                     runs/train/<run>/weights/best.pt
                                                 │
   video source ────────────┐                    │      configs/track/*.yaml
                            ▼                    ▼             │
                         scripts/run_tracking.py ◄──────────────┘
                                    │
                                    ▼   ← GPU work ends here, exactly once
              runs/track/<run>/<seq>/{tracks.parquet, masks.json,
                                      <seq>.txt, resolved_config.yaml}
                                    │
              ┌─────────────────────┼─────────────────────┐
              ▼                     ▼                     ▼
   scripts/eval_tracking.py  scripts/render_video.py   notebooks/
   (+ CVAT GT ──► gt.txt)     annotated / side-by-side  (analysis, figures)
              │
              ▼
      runs/eval/<name>/metrics.csv   (tidy: sequence, tracker, metric, value)
```

**The central invariant: inference runs once.** `run_tracking.py` is the only GPU consumer downstream of training. Evaluation, rendering, and every notebook read the artifact directory and nothing else. Consequences that are worth the discipline:

- re-scoring with a new metric, or re-rendering with a new overlay style, costs seconds and no GPU;
- tracker comparisons are exactly reproducible — the same detections back every figure;
- notebooks stay responsive because they never call the model.

---

## 4. Artifact schemas (normative)

### 4.1 Conventions used everywhere

- **Frame index**: 1-based, matching MOTChallenge. Convert at the edges, never internally.
- **Boxes**: `x, y, w, h` in pixels, `x, y` = top-left corner. No normalized coords in artifacts.
- **Masks**: COCO RLE (`pycocotools.mask.encode`), `counts` stored as an ASCII string.
- **Class ids**: dataset-local integers; names resolved from the `data` config, never hardcoded.
- **Track ids**: integers, unique within a sequence, stable across frames, **not** stable across trackers.

### 4.2 Tracking run — `runs/track/<run_name>/<sequence>/`

| File | Format | Content |
|---|---|---|
| `tracks.parquet` | Parquet | one row per detection |
| `masks.json` | JSON | `{"<frame>:<track_id>": {"size": [h, w], "counts": "..."}}` |
| `<sequence>.txt` | CSV, no header | MOTChallenge, ready for TrackEval |
| `resolved_config.yaml` | YAML | merged config + git SHA + weights path + timings |

`tracks.parquet` columns — exact names and dtypes:

| column | dtype | notes |
|---|---|---|
| `frame` | `int32` | 1-based |
| `track_id` | `int32` | `-1` for an unmatched detection |
| `cls` | `int16` | dataset-local class id |
| `conf` | `float32` | detection confidence |
| `x`, `y`, `w`, `h` | `float32` | pixels, top-left origin |

`<sequence>.txt` line format: `frame,track_id,x,y,w,h,conf,-1,-1,-1`.

### 4.3 Ground truth — `runs/gt/<sequence>/`

Produced by the CVAT converter, cached and reused:

```
runs/gt/<sequence>/
├── gt/gt.txt          # frame,id,x,y,w,h,1,cls,visibility
├── gt/masks.json      # same RLE keying as tracking artifacts
└── seqinfo.ini        # name, imDir, frameRate, seqLength, imWidth, imHeight
```

### 4.4 Training run — `runs/train/<run_name>/`

Ultralytics owns this layout; do not reimplement it. `weights/best.pt`, `weights/last.pt`, `results.csv`, `args.yaml`, plots, TensorBoard events. The only addition is `resolved_config.yaml` (§6).

### 4.5 Evaluation — `runs/eval/<name>/`

`metrics.csv` in **tidy long form** — one row per measurement, which is what the plotting code expects:

| column | example |
|---|---|
| `sequence` | `run1_2026_03_27_cam0` |
| `tracker` | `botsort_reid` |
| `domain` | `box` \| `mask` |
| `metric` | `HOTA` |
| `value` | `0.612` |

Sweeps append to `sweep_metrics.csv` with the extra swept-parameter columns.

---

## 5. Module contracts

Dependency direction is strictly downward; a module may import from modules **below** it in this list and never above.

```
utils, paths  ◄── config ◄── data ◄── track, train ◄── eval, viz
```

Concretely: `viz/` must not import `train/`; `eval/` reads artifacts and must not import `track/runner`; nothing imports `scripts/`.

### `paths.py`
The only module aware of the filesystem outside the repo.
```python
REPO_ROOT: Path
DATA_ROOT: Path          # env PT_DATA_ROOT, default REPO_ROOT/"data"
RUNS_ROOT: Path          # env PT_RUNS_ROOT, default REPO_ROOT/"runs"
def run_dir(kind: str, name: str, create: bool = True) -> Path   # kind: train|track|eval|gt|figures
```
Rationale for the defaults: `/media/data` is ~95 % full, the workspace nvme has far more headroom and is faster, so artifacts default to in-repo `runs/`; `PT_RUNS_ROOT` moves them when a run must be shared.

### `config.py`
```python
def load_config(path: Path, overrides: list[str] | None = None) -> dict   # "a.b=1" strings, YAML-typed
def dump_resolved(cfg: dict, out_dir: Path, extra: dict | None = None) -> Path
def git_sha(short: bool = True) -> str
```
`dump_resolved` writes `resolved_config.yaml` including `git_sha` and a dirty-tree flag. Every script calls it before doing work.

### `data/yolo_dataset.py`
Reads a YOLO-seg dataset for *inspection* (Ultralytics handles it for training): image/label enumeration, polygon parsing, per-class instance counts, mask-area statistics. Feeds notebook `00`.

### `data/cvat.py`
CVAT-for-video XML → canonical GT.
```python
def parse_cvat_video(xml_path: Path) -> CvatSequence
def cvat_to_mot(xml_path: Path, out_dir: Path, class_map: dict[str, int]) -> Path
```
Must handle: `<track id= label=>` grouping, per-frame `<box>` and `<polygon>`, `outside="1"` (track absent — emit no row and break the segment), `occluded="1"` (emit with reduced visibility), and frame-index rebasing to 1-based. Polygons are converted to RLE via `data/mot.py` so GT and predictions share one code path and cannot drift.

### `data/grape_track.py`, `data/grape_seg.py`, `data/fetch.py`
GRAPE-Track release layout → per-session YOLO detection datasets (hard-linked images) and MOTChallenge test sequences (`img1/` + `gt/`); GRAPE-Seg release layout → `data.yaml` per session or pooled; Zenodo download with MD5 check, or import of a local copy, with safe archive extraction. `grape_track.resolve_frames` establishes CVAT frame *i* ↔ image and reports every deviation; it raises rather than guess.

### `paper/pipeline.py`, `paper/report.py`
The reproduction of the paper's Tables 5–7, driven by `configs/paper/protocol.yaml`: `prepare`, `table5`, `table6`, `table7` (restartable), and `write_report` (reproduced vs `reference_results.yaml`). CLI: `scripts/reproduce.py`. See docs/REPRODUCING.md.

### `data/mot.py`
```python
def write_mot(df: pd.DataFrame, path: Path) -> None
def read_mot(path: Path) -> pd.DataFrame
def polygons_to_rle(polys, h, w) -> dict
def rle_to_mask(rle) -> np.ndarray
def mask_iou(a, b) -> float
```

### `train/trainer.py`
```python
def train(cfg: dict, data_cfg: Path) -> Path   # returns run dir
```
Sets seeds, resolves `project=RUNS_ROOT/"train"`, dumps the resolved config, delegates to `ultralytics.YOLO(...).train(**cfg)`. Fails fast with an explicit message if the dataset path in `data_cfg` does not resolve.

### `track/runner.py`
```python
def run_tracking(weights: Path, source: Path, tracker_cfg: Path, out_dir: Path, **kw) -> Path
```
Streams `model.track(..., stream=True, persist=True)` frame by frame and writes artifacts **incrementally** — a long video must never hold all masks in memory. Converts each `Results` object into the §4.2 schema at the boundary; Ultralytics types do not leak past this module.

### `track/artifacts.py`
The single reader/writer for tracking artifacts.
```python
def write_frame(writer, frame_idx, boxes, ids, clss, confs, masks) -> None
def load_tracks(run_dir: Path) -> pd.DataFrame
def load_masks(run_dir: Path) -> dict
def to_mot(run_dir: Path) -> Path
```
Every downstream consumer goes through `load_tracks` / `load_masks`. Nothing else parses these files.

### `eval/trackeval_adapter.py`
```python
def evaluate(gt_dirs: list[Path], track_run_dirs: list[Path], out_dir: Path,
             domains: tuple[str, ...] = ("box", "mask")) -> pd.DataFrame
```
Materializes the `gt/` + `trackers/` tree TrackEval expects, runs `HOTA`, `CLEAR`, `Identity` on `MotChallenge2DBox` (headline) and `MOTSChallenge` (mask IoU, secondary), and flattens the nested result dict into the §4.5 tidy frame. TrackEval's directory conventions stay quarantined inside this module.

### `eval/proxy.py`
Ground-truth-free diagnostics for tuning before GT exists: track-length distribution, ID churn per frame, fragment count, mean simultaneous tracks.

### `viz/style.py`
```python
PALETTE: list[str]                      # colorblind-safe categorical
def use_style() -> None                 # one matplotlib rcParams setup
def color_for_track_id(tid: int) -> tuple[float, float, float]   # deterministic hash -> palette
```
Deterministic colors mean a track keeps its color across frames, across figures, and across a rerun — essential for reading a tracking video.

### `viz/overlay.py`
```python
def draw_masks(img, masks, ids, clss, confs, alpha=0.45, contours=True, labels=True, trails=None) -> np.ndarray
```
Alpha-blended fill + crisp contour + rounded label chip (`id · class · conf`), optional centroid motion trail. Pure function of image + arrays: no file I/O, no model.

### `viz/video.py`
```python
def render_run(run_dir: Path, source: Path, out_mp4: Path, **style) -> Path
def render_comparison(run_dirs: list[Path], source: Path, out_mp4: Path, labels: list[str]) -> Path
```
Artifact-driven, GPU-free. `render_comparison` produces the side-by-side ByteTrack vs BoT-SORT video.

### `viz/plots.py`
```python
def training_curves(results_csv: Path | list[Path], ax=None)
def tracker_comparison(metrics: pd.DataFrame, metrics_to_show=("HOTA", "MOTA", "IDF1"))
def track_gantt(tracks: pd.DataFrame)      # track id vs frame — ID switches and fragmentation at a glance
def sweep_heatmap(sweep_metrics: pd.DataFrame, x: str, y: str, metric: str)
```
All take data and return axes/figures; saving is the caller's job (notebooks write to `runs/figures/`).

### `utils/`
`logging.py` (console + per-run file handler), `seed.py` (python/numpy/torch determinism), `video_io.py` (frame iteration, fps/size probing, shared by `track/` and `viz/`).

---

## 6. Config conventions

- One YAML per recipe, grouped by family under `configs/`. No absolute paths — dataset roots resolve through `PT_DATA_ROOT`.
- Every script accepts repeatable `--set key.sub=value` overrides applied on top of the file. Values are YAML-parsed, so `--set epochs=200` gives an int.
- **Reproducibility rule:** every run directory contains `resolved_config.yaml` with the fully merged config, the git SHA, and a dirty-tree flag. If it is not in the run dir, the run did not happen.
- Tracker YAMLs are copies of the Ultralytics defaults kept under version control, so a tuned tracker is a reviewable diff.

Example:
```bash
scripts/tmux_run.sh train_baseline \
  python scripts/train_seg.py \
    --config configs/train/yolo11n_seg_baseline.yaml \
    --data   configs/data/vineyard_seg.yaml \
    --set epochs=200 --set imgsz=1024
```

---

## 7. Naming & run conventions

| Thing | Scheme | Example |
|---|---|---|
| Training run | `<model>_<data>_<tag>` | `yolo11n_2026_grape_seg2` |
| Tracking run | `<train_run>_<tracker>_<tag>` | `yolo11n_2026_grape_seg2_bytetrack_conf25` |
| Sequence | `<site>_<date>_<cam>` | `run1_2026_03_27_cam0` |
| Tracker config | `<algo>[_<variant>].yaml` | `botsort_reid.yaml` |
| Eval run | `<comparison_name>` | `bytetrack_vs_botsort_v1` |
| Figures | `runs/figures/<notebook>_<figure>.{png,pdf}` | `04_hota_comparison.pdf` |

`tmux` sessions take the run name; logs go to `runs/logs/<name>.log`.

---

## 8. Extension recipes

**Add a tracker** — 1. copy an Ultralytics tracker YAML into `configs/track/<name>.yaml` and edit; 2. `run_tracking.py --tracker configs/track/<name>.yaml --name ...`; 3. pass the new run dir to `eval_tracking.py`. No library change.

**Add a dataset** — 1. new `configs/data/<name>.yaml` with `path` under `PT_DATA_ROOT`, `train`/`val`, `names`; 2. verify with notebook `00`; 3. reference it from a train config. No library change.

**Add a metric** — if TrackEval provides it, add its name to the metric list in `eval/trackeval_adapter.py`; if not, implement it in `eval/proxy.py` returning the same tidy columns. Charts pick it up automatically because they read tidy CSV.

**Add a plot** — add a function to `viz/plots.py` taking a DataFrame and returning axes; call it from a notebook. Never inline plotting code in a notebook. Use `viz/style.py` for all colors.

**Add a script** — argparse → `load_config` → `dump_resolved` → one library call. If a script needs more than ~50 lines, the missing piece belongs in the library.

**Add a GT format** — implement a converter in `data/` emitting the §4.3 layout, mirroring `cvat.py`. Everything downstream is unchanged.

---

## 9. Environment notes

- **GPU**: single RTX 3090 (24 GB). Batch size and `imgsz` in train configs assume that budget.
- **Python 3.12**, system prefix `/usr`, `PIP_BREAK_SYSTEM_PACKAGES=1`.
- **The venv is not optional.** The container is `osrf/ros:jazzy-desktop-full` and ships ROS's system OpenCV (`cv2 4.6.0` in `/usr/lib/python3/dist-packages`). Pip-installing `opencv-python` (an ultralytics dependency) system-wide lands in `/usr/local/...`, shadows it, and risks breaking `cv_bridge` and any future OpenVINS work in this container. Use `python3 -m venv --system-site-packages .venv`: ROS modules stay importable inside the venv, while torch/ultralytics/OpenCV stay out of `/usr`. Scripts run via `.venv/bin/python`; notebooks use the `segtrack` kernel registered from that venv.
- **Numpy** is no longer pinned `<2`. If ROS modules such as `cv_bridge` break inside the devcontainer venv, restore the pin there. The pixi environments have no ROS and use NumPy 2.
- **pixi** (`pixi.toml`, `pixi.lock`) is the reproducible host-side setup: a CPU environment (`default`) and a GPU one (`gpu`, PyTorch 2.11.0+cu130), both with Ultralytics 8.3.161 as used for the paper.
- **Disk**: `/media/data` ~95 % full (~103 G) and shared; workspace nvme has ~213 G. Artifacts default to `runs/` on the nvme — see `paths.py`.
- **Key dependencies**: `ultralytics`, `torch`/`torchvision` (CUDA 12), `opencv-python`, `numpy`, `pandas`, `pyarrow`, `pycocotools`, `trackeval==1.3.0` (HOTA; `motmetrics` available as a cross-check), `lap`, `imageio[ffmpeg]`, `matplotlib>=3.9`, `seaborn`, `pyyaml`, `tensorboard`, `jupyterlab`, `ipykernel`, `nbstripout`.
- **Notebooks** are committed as `.ipynb` with the `nbstripout` git filter installed, so outputs never enter diffs; figures are exported to `runs/figures/` instead.
- **Devcontainer**: `postCreateCommand` points at `scripts/postcreate.sh`, which runs `scripts/setup_env.sh` and builds the OpenVINS workspace only if `scripts/build_openvins_ws.sh` exists — it doesn't yet, so that step is skipped, not failed. The Dockerfile also installs `tmux` (needed for §1's long-job workflow) and `python3-venv` (needed by `python3 -m venv`), neither of which `osrf/ros:jazzy-desktop-full` ships.

---

## 10. Status

| Component | State | Notes |
|---|---|---|
| `docs/ARCHITECTURE.md` | implemented | this file |
| `scripts/postcreate.sh` + devcontainer fix | implemented | `devcontainer.json` now sets `postCreateCommand`; `postcreate.sh` skips the OpenVINS build cleanly when `build_openvins_ws.sh` is absent; `tmux` and `python3-venv` added to the Dockerfile (both were missing, and required by §1's tmux workflow and `setup_env.sh` respectively) |
| `scripts/setup_env.sh`, `pyproject.toml`, `requirements.txt`, `.gitignore` | implemented | venv + editable install + Jupyter kernel + `nbstripout --install`; `.gitattributes` wires the filter to `*.ipynb` |
| `paths.py`, `config.py`, `utils/` | implemented | unit-tested (`tests/test_config.py`) |
| `data/mot.py`, `data/cvat.py` | implemented | unit-tested against synthetic fixtures; `cvat.py` also handles the real GRAPE-Track exports (CVAT *job* exports without `<original_size>`, and bare exports without `<meta>`) |
| `data/yolo_dataset.py` | implemented | feeds notebook `00`; unit-tested against `tests/fixtures/yolo_dataset/` |
| `train/trainer.py`, `scripts/train_seg.py`, `scripts/val_seg.py` | implemented, unverified | lazy-imports `ultralytics`/`torch` so the rest of the library stays usable without the GPU stack installed; not yet run end-to-end (no GPU / dataset in the dev sandbox) |
| `track/artifacts.py`, `track/runner.py`, `scripts/run_tracking.py` | implemented | `artifacts.py` unit-tested (`tests/test_artifacts.py`); `runner.py`'s Ultralytics `Results` conversion is implemented but unverified end-to-end (no GPU) |
| `eval/trackeval_adapter.py`, `eval/proxy.py`, `scripts/eval_tracking.py` | implemented | box domain verified end to end against `trackeval==1.3.0` (`tests/test_paper.py`: ground truth scored against itself gives 1.0; swapped ids give the expected ID switches). Fixed: `SEQ_INFO` must map sequence → frame count. Mask domain still unverified on real data |
| `data/grape_track.py`, `data/grape_seg.py`, `data/fetch.py` | implemented | run on all 30 real GRAPE-Track sequences; frame alignment checked visually on 5 of them, including the 4 repaired ones; GRAPE-Seg verified on a stand-in with the published layout only; Zenodo download untested (records not public yet) |
| `paper/`, `scripts/reproduce.py`, `configs/paper/` | implemented | full chain verified with `--smoke` on CPU; full GPU reproduction not yet run |
| `viz/style.py`, `viz/overlay.py`, `viz/video.py`, `viz/plots.py` | implemented | palette validated with the dataviz skill's CVD checker; `overlay.py` unit-tested, `video.py`/`plots.py` manually verified against synthetic runs |
| `scripts/tmux_run.sh`, `scripts/sweep_trackers.py`, `scripts/render_video.py` | implemented | `tmux_run.sh` manually verified (session + log file); `sweep_trackers.py` composes already-tested `run_tracking`/`evaluate`, unverified end-to-end |
| `notebooks/00`–`04` | implemented | composition-only, each cell parses; not executed against real artifacts (none exist yet) |
| `tests/` smoke tests | implemented | 23 tests: CVAT round-trip, RLE round-trip, artifact round-trip, overlay renders, plus config/yolo_dataset/proxy |
| `README.md` quickstart | implemented | replaces the template text; `EXAMPLE.md` removed (unused once the template text was gone) |

### Open item

GPU reproduction of Tables 5–7 has not been run with this code yet, and the paper's protocol assumptions listed in docs/REPRODUCING.md need confirming by the authors. The legacy `configs/data/vineyard_seg.yaml` still points at a dev-container path.

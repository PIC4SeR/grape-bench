# Reproducing the paper's results

This guide reproduces the Technical Validation of the GRAPE data descriptor
(*GRAPE: A multi-season vineyard image dataset for grape cluster detection and
tracking*; [project page](https://audritogiorgio.github.io/GRAPE/)):

![Vineyard layout and splits](assets/vineyard_layout.png)

| Table | What | Data | Models |
|---|---|---|---|
| 5 | Detection: precision, recall, mAP50, mAP75, mAP50-95 per session | GRAPE-Track | 6 × YOLOv8n, one per session |
| 6 | Tracking: HOTA, DetA, AssA, MOTA, IDF1, ID switches per session, BoT-SORT vs ByteTrack | GRAPE-Track | the 6 detectors of Table 5 |
| 7 | Segmentation: box and mask mAP50-95, mAP50, P, R per session and pooled | GRAPE-Seg | 7 × YOLOv8n-seg |

## Quick start

You need Linux, an NVIDIA GPU with a driver for CUDA 13 (version 580 or
newer), about 20 GB of free disk space, and [pixi](https://pixi.sh).

```bash
git clone https://github.com/PIC4SeR/grape-bench && cd grape-bench

pixi run -e gpu fetch       # download GRAPE-Track and GRAPE-Seg from Zenodo into data/
pixi run -e gpu smoke       # optional: check every step in a few minutes
pixi run -e gpu reproduce   # prepare data, train, track, score, write the report
```

`reproduce` ends by printing `runs/paper/report.md`, which shows every
reproduced value next to the paper's value and the difference. The exact
software stack is pinned in `pixi.lock`; pixi installs it on first use.

`smoke` runs every step on CPU for one session, with one epoch on a few
images, and writes `runs/smoke/report.md`. Its numbers are meaningless; it
only shows that the data and environment are in order before you commit a GPU
for a day. It works without a GPU, in the CPU environment too (`pixi run smoke`).

## Steps

`pixi run -e gpu reproduce` runs these steps in order. Each is also a command
of its own, run with `pixi run -e gpu python scripts/reproduce.py <step>`:

| Step | Does | Writes |
|---|---|---|
| `fetch` | Downloads the Zenodo records and checks their MD5 checksums, then extracts them | `data/GRAPE-Track/`, `data/GRAPE-Seg/` |
| `prepare` | Converts the CVAT annotations into a YOLO detection dataset per session and a MOTChallenge test sequence per session; writes GRAPE-Seg `data.yaml` files | `data/prepared/`, including `preparation.json` |
| `table5` | Trains one detector per session with the Table 4 recipe, scores it on the test split | `runs/paper/train/det_<session>/`, `runs/paper/table5.csv` |
| `table6` | Runs BoT-SORT and ByteTrack with each session's detector over that session's test sequence, scores with TrackEval | `runs/paper/track/`, `runs/paper/table6.csv` |
| `table7` | Trains one segmentation model per session and one on all sessions, scores each on its test split | `runs/paper/train/seg_<name>/`, `runs/paper/table7.csv` |
| `report` | Compares reproduced and reported numbers, records the software and GPU used | `runs/paper/report.md`, `runs/paper/environment.json` |

Useful options (all steps):

- `--sessions 2025_06_27 2025_07_11` runs only these sessions.
- `--tables 5 6` (with `all`) runs only these tables.
- `--device 0` picks a GPU.
- `--data-dir PATH` keeps datasets elsewhere; setting `PT_DATA_ROOT` does the same.
- `--out PATH` writes results elsewhere.

**Interruptions.** Every step continues where it stopped. Finished trainings
are not repeated, and an interrupted training resumes from its last epoch. To
retrain a model, delete its folder under `runs/paper/train/`. `--force`
recomputes tracking and metrics, but not training.

**Without Zenodo access.** If a record is not public yet, `fetch` says so.
Import a local copy instead, as archives or as extracted folders:

```bash
pixi run fetch --track-from /path/to/GRAPE-Track --seg-from /path/to/GRAPE-Seg
```

## How the protocol is encoded

Every choice lives in [`configs/paper/`](../configs/paper):

| File | Content | Paper |
|---|---|---|
| `protocol.yaml` | sessions, splits, trackers, Zenodo records, data fixes | Table 1, Fig. 3, Data Records, Technical Validation |
| `train_detect.yaml` | YOLOv8n training recipe | Table 4 |
| `train_segment.yaml` | YOLOv8n-seg training recipe (same settings) | Table 4 |
| `trackers/botsort.yaml`, `trackers/bytetrack.yaml` | Ultralytics 8.3.161 default tracker settings | Table 6 |
| `reference_results.yaml` | The numbers printed in the paper | Tables 5–7 |

**Splits.** GRAPE-Track sections `split10_1`–`split10_3` are used for
training, `split10_4` for validation (model selection) and `split02_1` for
testing ("splits 1-3 as training set, split 4 as validation set and split 5
for testing"). GRAPE-Seg uses the train/val/test folders of each session.

**Training settings.** Table 4 lists the recipe. Settings the paper does not
list keep their Ultralytics 8.3.161 default; for example, early stopping after
100 epochs without improvement (`patience: 100`) and mosaic augmentation.

### Assumptions to confirm

The paper does not state these points. The defaults below are marked
`ASSUMPTION` in `protocol.yaml` and are easy to change there:

1. **Table 6 sequences.** Tracking is scored on each session's test sequence
   (`split02_1/<session>`), using the detector trained for that session.
2. **Table 6 detector settings.** Ultralytics' tracking defaults apply,
   including a detection confidence threshold of 0.1.
3. **Table 7 models.** One model is trained per session, plus one on all six
   sessions pooled (the "complete dataset" row). Each is scored on its own test
   split, not its validation split.
4. **Early stopping.** Ultralytics' default `patience: 100` applies, so a run
   can stop before 200 epochs.

## Known problems in the GRAPE-Track archives

`prepare` checks that every annotated CVAT frame maps to the right image, and
it reports anything unusual in `data/prepared/preparation.json`. In the
archives this code was developed against, four sequences needed handling:

| Sequence | Problem | Handling |
|---|---|---|
| `split02_1/2025_08_14` | `frames/` also contains the 301 frames of `split10_1/2025_08_14`, plus that sequence's timestamp file | Those frames are removed (fix in `protocol.yaml`); the remaining 489 match the CVAT job |
| `split10_3/2025_07_28` | The timestamp file lists frames of a different recording | Frames are ordered by file name; their count matches the CVAT job |
| `split10_4/2025_10_02` | Frames are named `img_*.jpg`, but the timestamp file lists `frame_*.jpg` | Frames are ordered by file name; their count matches the CVAT job |
| `split10_1/2025_06_27` | The CVAT job has 306 frames, but only 260 images exist | The 8 boxes on CVAT frames 260–262, which have no image, are dropped |

Each fix applies only when its problem is present, so a corrected release
needs no code change. `prepare` stops with an explicit error if it cannot
establish a sequence's frame order, so a mismatch is never silently ignored.

## Expected agreement

GPU training is not bit-for-bit deterministic, even with a fixed seed. Expect
the reproduced numbers to differ slightly from the paper. A different GPU or
driver can increase the difference. `environment.json` records what was used.
The paper used Ultralytics 8.3.161, PyTorch 2.11.0+cu130, CUDA 13.2 and an
NVIDIA GeForce RTX 3090.

## Resources

- **Disk:** GRAPE-Track takes 2.4 GB and GRAPE-Seg 1.6 GB. The GPU environment
  takes about 7 GB, and training runs a few GB. Prepared datasets use hard
  links, so they take almost no space.
- **Time:** 13 trainings of 200 epochs. On one RTX 3090 this should take
  roughly a working day; this is an estimate, not a measured time. Tracking
  and scoring take minutes.
- **GPU memory:** batch size 8 at 640×640 needs well under 8 GB.

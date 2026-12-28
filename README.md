# Stars and satellite streaks

Finds stars (blobs) and satellite trails (streaks) in raw 16-bit telescope frames. A classical
detector and a small CNN are combined, and a Transformer is trained and scored for comparison. The
method, the results and the answers to the questions of the assignment are in the written report,
which is submitted separately. Libraries, outside data and tools are listed in
[DISCLOSURES.md](DISCLOSURES.md).

## Setup

You need [uv](https://docs.astral.sh/uv/). It installs Python and all libraries. Everything runs
on a CPU.

```bash
uv sync
```

Put the 30 FITS files in `data/raw/`. The trained weights and the results are already in place.

## Run the detector

```bash
uv run starburst predict                      # all 30 frames
uv run starburst predict path/to/frame.fits   # any other frame
```

The first form writes `outputs/detections_all30.csv` and `outputs/overlays/`. The second writes the
same two things to `outputs/predictions/`. Both print how long each step took, for the network alone
and in total.

## Reproduce everything

Run the stages in this order. Each one reads the results of the earlier ones.

```bash
uv run starburst classical    # pre-processing and the classical detector
uv run starburst labels       # star catalogue, star positions, training labels, synthetic objects
uv run starburst truth        # which streaks are real, for scoring only
uv run starburst train        # all 18 networks
uv run starburst detect       # every network on every frame
uv run starburst evaluate     # confidences, combined detector, scores
uv run starburst predict      # CSV and annotated images of all 30 frames
uv run pytest                 # tests, which need neither data nor weights
```

On 32 cores, training all 18 networks takes about 3.5 hours and running them on every frame about
1.5 hours. `predict` takes about ten minutes for the 30 frames, and the other stages a few minutes
each. To redo only the two delivered networks, use `train cnn-0 transformer-0` and
`detect classical cnn-0 transformer-0`.

The first run of `labels` downloads the star catalogue (18 MB) to `data/stars.parquet`. This is
the only step that needs the internet. The archive is often busy, and the download then waits and
tries again, so it can take ten minutes.

## Settings

Every threshold, seed and split is in `configs/`.

| File | Content |
|---|---|
| `data.yaml` | Folders, number of cores, and the split into training, validation and test frames |
| `preprocessing.yaml` | Sky level, noise, stripes and hot pixels |
| `classical.yaml` | Classical detector |
| `labels.yaml` | Star catalogue, training labels, synthetic stars and streaks |
| `network.yaml` | Networks, training recipes and seeds, tiling, combined detector |
| `evaluation.yaml` | Truth for scoring, matching rule, scores |

## Results

| Path | Content |
|---|---|
| `outputs/detections_all30.csv` | Detections in all 30 frames |
| `outputs/overlays/` | Full-size annotated images of all 30 frames (in the zip file, too large for Git) |
| `outputs/labels_yolo/` | Training labels for the 19 training and validation frames |
| `outputs/weights/` | Trained weights of the CNN and the Transformer, and the fitted confidences |
| `outputs/metrics.json` | Scores of every method on every split |

**CSV.** One row per detection. `x` and `y` are pixels of the full frame, where (0, 0) is the
middle of the first pixel of the array. `snr` is the total signal-to-noise ratio and `confidence`
the probability that the detection is real. `length_px` and `angle_deg` describe streaks and are 0
for stars. The angle runs from +x towards +y.

**YOLO labels.** Oriented boxes in the format of Ultralytics: the class (0 blob, 1 streak), then
four corners as fractions of the frame. The pictures that YOLO needs beside the labels are not
included because of their size. `data.yaml` in that folder says where to put them.

## Code

| Path | Content |
|---|---|
| `src/starburst/cli.py` | The stages, and which files each of them reads and writes |
| `src/starburst/config.py` | Reads and checks the settings |
| `src/starburst/preprocess.py` | Raw counts to signal-to-noise ratio |
| `src/starburst/shapes.py` | Shape of stars and streaks, filters |
| `src/starburst/classical.py` | Classical detector |
| `src/starburst/stars.py` | Star catalogue, direction of the cameras, position of every star |
| `src/starburst/labels.py` | Training labels |
| `src/starburst/synthetic.py` | Synthetic stars and streaks |
| `src/starburst/network.py`, `training.py` | CNN and Transformer, and how they are trained |
| `src/starburst/detect.py` | Networks on full frames, and the combined detector |
| `src/starburst/truth.py` | Truth for scoring |
| `src/starburst/motion.py` | Satellites followed from frame to frame |
| `src/starburst/evaluate.py` | Matching, confidences and scores |
| `src/starburst/overlay.py` | Annotated images |
| `notebooks/preprocessing.ipynb` | The pre-processing step by step, without code from this repository. Its last step needs the results of `classical` and `labels` |

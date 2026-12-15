# Basal-lamina segmentation: how the code works and how to run it

Challenge 1.12 (Charité / HU Berlin), ML for Microscopy Hackathon 3.

The code lives in the `bmseg` package (`src/bmseg/`). There are two segmentation models with the same
interface (`fit(images, px_nm, masks)` and `predict(img, px_nm) -> (mask, prob)`), and they share the
loader, the post-processing and the evaluation:

| File | What it does, in one line |
| --- | --- |
| `src/bmseg/io/nexus.py` | The team's loader (was `nexus_image_dataset.py`): reads NeXus files into image, mask, pixel size in nm and metadata |
| `src/bmseg/segment/classical.py` | Classical model: random-forest pixel classifier on multi-scale and context features (CV F1 0.27) |
| `src/bmseg/segment/unet.py` | U-Net with a pretrained ResNet18 encoder, same inputs and outputs (CV F1 0.72, the main model) |
| `src/bmseg/postprocess.py` | Turns a probability map into a clean mask: hysteresis threshold, then keep long, band-shaped pieces |
| `src/bmseg/evaluate.py` | Metrics (centre-line F1, Dice) and the 3-fold cross-validation, for either model |
| `scripts/run_cv.py` | Command-line entry point: `--model classical` or `--model unet`, writes `results/cv_<model>.csv` |
| `scripts/download_data.sh` | Downloads the 18 annotated-pair files from NOMAD |
| `tests/test_evaluate.py` | Quick checks of the metrics and the folds (`pytest`, 2 s) |

The order in which they depend on each other:

```
scripts/run_cv.py -> bmseg.evaluate -> bmseg.io.nexus            (load arrays)
                                    -> bmseg.segment.classical   (features, random forest)
                                       or bmseg.segment.unet     (U-Net; reuses the classical
                                                                  preprocessing and context maps)
                                    -> bmseg.postprocess         (threshold, shape filter)
```

The models never read files. They only take numpy arrays, so a model can be swapped without touching
the loader or the evaluation.

---

## 1. How to run it (order and commands)

### Step 1: get the latest code and make a branch

```bash
git switch main && git pull
git switch -c feature/unet
```

Unzip `unet_update.zip` at the repo root. It overwrites `classical.py`, `evaluate.py`, `run_cv.py`,
`pyproject.toml` and this guide, and adds `src/bmseg/segment/unet.py`.

(First-time setup of the package layout, if your clone does not have `src/bmseg/` yet: move the loader
with `git mv nexus_image_dataset.py src/bmseg/io/nexus.py`, then copy in the rest of `bmseg_repo/`.)

### Step 2: install the dependencies

The team uses [uv](https://docs.astral.sh/uv/). Install it once (`curl -LsSf https://astral.sh/uv/install.sh | sh`
on macOS/Linux, or `pip install uv`), then:

```bash
uv sync --extra dev --extra unet   # creates .venv, installs everything including PyTorch (CPU is fine)
git add uv.lock                    # commit the lock file: everyone gets the exact same versions
```

`--extra unet` adds torch, torchvision and segmentation-models-pytorch (about 1 GB of downloads the first
time). Leave it out if you only run the classical model. The package is installed in editable mode, so
`import bmseg` works from scripts, notebooks and tests. Prefix every command with `uv run`, or activate the
environment once with `source .venv/bin/activate`. Add dependencies with `uv add <package>`, not `pip install`.

### Step 3: put the data in place

The loader expects the NeXus files in one folder, named as on NOMAD:

```
data/TEM_nxs_files/
    Os80_IIb_05.nxs               <- raw image (input)
    Os80_IIb_05_Basallamina.nxs   <- same image + mask in event2 (ground truth)
    ... the same for 11, 17, 26, 28, 38, 39, 44, 46
    (28 is spelled Os80_IIb_28_Basallmina.nxs; the loader's pattern *mina.nxs catches both spellings)
```

Either unzip `tem_annotated_pairs.zip` into that folder, or run `bash scripts/download_data.sh` (it skips
files that are already there). The other 37 raw images can sit in the same folder; the CV ignores them.
`.gitignore` keeps `data/` and `results/` out of git.

### Step 4 (optional): check the loader and run the tests

```bash
uv run pytest -q tests                    # 3 tests, about 2 s
uv run python src/bmseg/io/nexus.py       # loader smoke test: writes 5.png and 5a.png
```

`5.png` is the 6th raw image in sorted order (a list position, not the image number) and `5a.png` is the
mask of image 05. If both appear, the data and the loader are fine.

### Step 5: run the cross-validation for both models

```bash
uv run python scripts/run_cv.py data/TEM_nxs_files --model classical   # about 10 min on 4 cores
uv run python scripts/run_cv.py data/TEM_nxs_files --model unet        # about 45 min on 4 cores
```

Both use the same folds, the same threshold tuning on a validation image and the same metric, so the
two CSVs are directly comparable. The U-Net prints its loss every 100 training steps (it should fall from
about 1.1 to about 0.5), then one block per fold:

```
fold 1: validation image 46, F1 0.82 with hi=0.5 lo=0.3 min_len_nm=1000
  test 05 (15.61 nm/px): F1 0.49  P 0.48  R 0.49  Dice 0.48
  ...
CV over 9 images: centre-line F1 0.72 (range 0.49-0.93), precision 0.75, recall 0.73, Dice 0.55
wrote results/cv_unet.csv
```

The first U-Net run downloads the ResNet18 ImageNet weights (45 MB) from download.pytorch.org. If that
fails it warns and trains from scratch, which scores much lower, so check for the warning.

Tips for the long run: plug in the laptop, start it before a meeting or lunch, and do not run both models
at the same time. For a quick check that the U-Net code works, train a short model in Python first
(`UNetModel(UNetParams(steps=20))`, see section 4b), which takes under a minute.

### Step 6: read the results

`results/cv_classical.csv` and `results/cv_unet.csv` have one row per test image: the fold, the image
number, the pixel size, the four scores, and the thresholds chosen for that fold. Section 6 compares them.
Put both summary lines in the PR description.

### Step 7: train the final U-Net and segment all 46 images

The CV only measures quality. For the measurements (thickness, gaps), train once on all 9 annotated
images and predict every raw image (about 15 min of training, a few seconds per image):

```python
from pathlib import Path
import numpy as np
from bmseg.evaluate import load_annotated
from bmseg.io.nexus import NexusImage
from bmseg.segment.unet import UNetModel, UNetParams

data = load_annotated("data/TEM_nxs_files")            # {number: (image, px_nm, mask)}
images, px, masks = zip(*data.values())
model = UNetModel(UNetParams()).fit(images, px, masks)  # defaults hi=0.5, lo=0.3, min_len_nm=1000,
model.save("results/unet_all9.pt")                      # the values all three folds chose

out = Path("results/masks"); out.mkdir(parents=True, exist_ok=True)
for f in sorted(Path("data/TEM_nxs_files").glob("Os80_IIb_??.nxs")):
    im = NexusImage(str(f))
    mask, prob = model.predict(im.image, im.pixel_width_nm)
    np.save(out / f"{f.stem}_mask.npy", mask)
    np.save(out / f"{f.stem}_prob.npy", prob.astype(np.float16))
```

Later, reload with `model = UNetModel.load("results/unet_all9.pt")` instead of training again.
The classical model works the same way with `BMBaseline(Params(hi=0.5, lo=0.4))` from
`bmseg.segment.classical` (no `save`/`load`; it trains in about 3 minutes).

### Step 8: commit and open a pull request

```bash
git add pyproject.toml uv.lock src scripts docs
git commit -m "Add U-Net segmenter; CV comparison with classical model"
git push -u origin feature/unet
```

Open the PR from the link git prints, paste both CV summary lines into the description, and ask a
teammate to review it. Do not commit `results/` or the `.pt` model file (they are gitignored).

---

## 2. The data facts behind the design

These were checked on the 9 annotated images and drive most of the choices below.

| Fact | Consequence |
| --- | --- |
| Three magnifications: 15.61 nm/px (05), 5.51 nm/px (11, 28, 38, 39), 3.38 nm/px (17, 26, 44, 46) | Every size is set in nm and converted per image. Folds mix magnifications |
| Raw and annotated images line up pixel for pixel. The mean difference outside the mask is about 1 grey level | The raw image is the input and the annotated file gives only the mask |
| The annotation was burnt into the annotated image: texture inside the mask is altered | Never train on `event1` of the `_Basallamina` file |
| At full resolution the basal lamina is a smooth, medium-grey band between two dark cell membranes, often lighter than the cytoplasm | A "dark line" filter fails (tested: F1 0.06). Texture and context must be learned |
| The membrane covers only 1 to 4 % of each image | Balanced sampling and class weights |
| The masks were drawn with brushes 10 to 27 px wide | Main metric: centre-line F1 with a tolerance, not pixel Dice |

---

## 3. `src/bmseg/io/nexus.py` (the loader, formerly `nexus_image_dataset.py`), in detail

**In general:** it opens one NeXus file, returns the image (or mask) as a numpy array, converts the axis
coordinates to nanometres, derives the pixel size, and collects the metadata. A dataset class loads a
whole folder.

### Module constant

- `NANOMETRES_PER_UNIT`: conversion factors from the axis units stored in the file (`nm`, `um`, `µm`,
  `μm`) to nanometres. Two different "micro" characters are listed, because files can use either.

### `_read_axis_nm(dataset)`

1. Reads the `units` attribute of an axis dataset (`axis_i` or `axis_j`).
2. If it is stored as bytes, it decodes it to text.
3. If the unit is unknown, it raises an error rather than silently returning wrong sizes.
4. Returns the axis values multiplied into nanometres: the position of each pixel column or row in nm.

### `_pixel_size_nm(axis_nm)`

Returns the mean spacing between neighbouring axis values (the pixel size in nm), or `None` if the axis
has fewer than 2 values. `abs` makes it work for axes that run backwards.

### `_read_metadata(group)`

Walks every dataset under an HDF5 group (`visititems`), reads its value (as text if it is a string
dataset) and its attributes, and returns `{relative path: {"value": ..., "attributes": ...}}`. Used for
the instrument and processing metadata. Returns `{}` if the group does not exist.

### `class NexusImage`

`NexusImage(path, event=1)` loads one image from one file.

- `event=1` reads `entry1/measurement/event1/image1/image_2d/real`, the micrograph.
- `event=2` reads `event2`, the mask, and converts it to `bool` (True = basal lamina).
- Attributes set:
  - `image`: the 2-D numpy array (`uint8` image or `bool` mask)
  - `x_nm`, `y_nm`: pixel coordinates in nm
  - `pixel_width_nm`, `pixel_height_nm`: pixel size in nm. **The baseline needs `pixel_width_nm`**
  - `metadata`: the title, processing metadata, and instrument metadata (`entry1/measurement/instrument`)
  - `height_px`, `width_px`, `dtype`, `field_width_um`, `field_height_um`
- `save_png(path)`: writes the array as a PNG, for a quick visual check.

### `class NexusImageDataset`

`NexusImageDataset(data_dir)` loads a whole folder.

- Raises `FileNotFoundError` if the folder does not exist.
- `images`: a list of `NexusImage(event=1)` for every file named `Os80_IIb_??.nxs` (raw images only,
  sorted by name). It is a list, so `images[5]` means "6th file", not "image 05".
- `annotations`: a dict `{image number: NexusImage(event=2)}` for every file matching
  `Os80_IIb_??_*mina.nxs`. The number comes from the file name (`Os80_IIb_05_...` gives 5).

### `__main__` block (loader)

Loads `data/TEM_nxs_files` and saves `5.png` and `5a.png` as a smoke test.

---

## 4. `src/bmseg/segment/classical.py` and `src/bmseg/postprocess.py` (the model), in detail

**In general:** an ilastik-style pixel classifier.

1. Bring every image to a common 8 nm pixel grid and normalise its contrast.
2. Compute 30 filter responses per pixel at physical scales from 16 to 512 nm, plus 2 anatomical-context
   distances.
3. A random forest learns which combinations mean "basal lamina".
4. Its probability map is thresholded with hysteresis.
5. Only long, band-shaped pieces are kept.
6. The mask is returned on the original pixel grid.

### `Params` (all settings in one place)

| Field | Default | Meaning and reason |
| --- | --- | --- |
| `work_px_nm` | 8.0 | Working pixel size. Images finer than 8 nm are downsampled; coarser ones (15.6 nm) are left as they are, never upsampled. This makes features comparable across magnifications and makes the 3.38 nm images about 5 times faster to process |
| `clahe_tile_nm` | 2000 | Window for local contrast equalisation (CLAHE), in nm. Mean brightness varies from 114 to 165 between images |
| `feature_sigmas_nm` | 16 to 512 | Filter scales: 16 to 64 nm see the membrane edges and its band (about 50 to 150 nm wide), and 128 to 512 nm see the surrounding tissue |
| `n_trees`, `max_depth` | 100, 16 | Random-forest size: enough to be stable, small enough to train in about a minute |
| `samples_per_image` | 60000 | Pixels sampled per training image. Using all 4 million would be slow and mostly redundant |
| `pos_fraction` | 0.3 | 30 % of the sample is membrane (it is only 1 to 4 % of the image), so the forest sees enough positives |
| `prob_smooth_nm` | 16 | Light smoothing of the probability map, to remove pixel noise before thresholding |
| `hi`, `lo` | 0.6, 0.4 | Hysteresis thresholds. Pixels above `hi` are seeds, and pixels above `lo` are kept if connected to a seed. This keeps faint stretches attached instead of breaking them into false "interruptions". Tuned per fold in `bmseg.evaluate` |
| `min_len_nm` | 3000 | Drop pieces whose centre line is shorter than this. Tuned per fold |
| `min_elong` | 3.0 | Drop pieces whose length / mean width is below 3 (blobs, not bands) |
| `seed` | 0 | Makes sampling and the forest reproducible |
| `context` | True | Switch the anatomical-context features on or off |
| `context_sigma_nm` | 250 | Smoothing used to find air space and dark bodies |
| `context_clip_nm` | 3000 | Distances are capped at 3 µm: beyond that they carry no information |
| `neg_ring_fraction`, `neg_ring_nm` | 0.4, (100, 500) | 40 % of the "not membrane" training pixels are drawn from a 100 to 500 nm ring around the membrane, where the look-alikes are. Raised CV precision from 0.18 to 0.21 |
| `neg_tissue_only` | False | `True` would drop air from the negatives. Tested: F1 fell to 0.16, because the model then marks air |

### `_prepare(img, px_nm, p)`

1. `scale = min(1, px_nm / work_px_nm)`: the resampling factor (below 1 means downsample).
2. Converts the image to float in the range 0 to 1.
3. If `scale < 1`, it downsamples with anti-aliasing (so fine noise does not alias into fake texture).
4. `wpx = px_nm / scale`: the working pixel size in nm, used by every later step to convert nm to pixels.
5. CLAHE with a tile of `clahe_tile_nm / wpx` pixels: per-image contrast normalisation.
6. Returns the prepared image, `wpx` and `scale`.

### `features(img, px_nm, p)`

1. Calls `_prepare`.
2. Converts each scale from nm to working pixels.
3. `skimage.feature.multiscale_basic_features` at those 6 scales computes, per scale, the smoothed
   intensity, the edge strength (gradient) and two Hessian eigenvalues (texture: how band-like or
   blob-like the neighbourhood is). That makes 24 features.
4. Adds the local standard deviation at the 4 finest scales (4 features). The basal lamina is smoother
   than cytoplasm, so a low local variance is a strong cue.
5. If `p.context` is set, it adds the 2 context features (below).
6. Returns an array of shape (height, width, 30) at the working resolution, plus `wpx` and `scale`.

### `context_features(x, wpx, p)`

Encodes the biology document's point that **anatomical context identifies the correct structure**: in
the lung the basal lamina lies in the thin blood-air barrier, between the alveolar air space and the
capillary.

1. Smooths the image strongly (250 nm), so only large regions remain.
2. **Air space:** brighter than Otsu's threshold, keeping only regions of 1 µm² or more.
3. **Dark bodies** (erythrocytes in capillaries, nuclei): the darkest 10 % of the tissue, keeping only
   regions of 0.25 µm² or more.
4. For every pixel, the distance in nm to the nearest air and to the nearest dark body, capped at 3 µm
   and scaled to 0 to 1.

This step lifted the CV F1 from 0.21 to 0.26 and the precision from 0.14 to 0.20.

### `class BMBaseline`

- `__init__(p)`: stores the parameters and creates the random forest. `class_weight="balanced_subsample"`
  further balances membrane against background, and `n_jobs=-1` uses all CPU cores.
- `fit(images, px_sizes, masks)`: for each training image, it computes the features, resizes the mask to
  the working grid (nearest neighbour, so it stays binary), samples 30 % membrane and 70 % background
  pixels, and stacks them. Then it trains the forest once on all samples. Returns `self`, so you can
  write `BMBaseline(p).fit(...)`.
- `predict_proba(img, px_nm)`: features, then the forest's probability of "membrane" for every pixel,
  then light smoothing. Returns the probability map on the working grid, plus `wpx` and `scale`.
- `predict(img, px_nm)`: `predict_proba`, then `postprocess`, then resizes both the mask and the
  probability back to the **original image grid**. Returns `(mask, prob)`.

### `postprocess(prob, wpx, p)` (in `src/bmseg/postprocess.py`)

1. Hysteresis threshold with `lo` and `hi`.
2. Labels the connected pieces (8-connectivity).
3. For each piece: the length is the number of skeleton pixels times `wpx` (nm), and the mean width is
   the area divided by the length.
4. Keeps a piece only if it is at least `min_len_nm` long and at least `min_elong` times longer than it
   is wide. This removes chromatin specks, vesicles and other blobs.

### `centreline_f1(pred, gt, px_nm, tol_nm=60)` (in `src/bmseg/evaluate.py`)

1. Skeletonises both masks to their 1-pixel centre lines.
2. **Precision:** the share of predicted centre-line pixels lying within 60 nm of the true centre line.
3. **Recall:** the share of true centre-line pixels lying within 60 nm of the predicted centre line.
4. Returns `(F1, precision, recall)`.

The tolerance is in nm, so it means the same at every magnification. It ignores the brush width of the
annotation, which is not a property of the tissue.

### `dice(a, b)` (in `src/bmseg/evaluate.py`)

The standard pixel overlap, `2 |A ∩ B| / (|A| + |B|)`. It is reported for completeness, but it mostly
measures how wide the annotation brush was.

---

## 4b. `src/bmseg/segment/unet.py` (the U-Net), in detail

**In general:** a U-Net with an ImageNet-pretrained ResNet18 encoder. It reuses the classical model's
preprocessing (8 nm grid, CLAHE, context maps) and post-processing, and has the same `fit` / `predict`
interface, so `scripts/run_cv.py --model unet` scores it with the same folds and metric.

Install the extra dependencies once: `uv sync --extra dev --extra unet` (PyTorch CPU, torchvision,
segmentation-models-pytorch). The first run downloads the ResNet18 weights (45 MB) from
download.pytorch.org.

### `UNetParams`

It inherits every field of the classical `Params` (working pixel size, CLAHE, context settings,
post-processing thresholds) and adds:

| Field | Default | Meaning and reason |
| --- | --- | --- |
| `encoder`, `pretrained` | resnet18, True | A small pretrained encoder. With 6 training images, pretrained filters matter more than depth, and resnet18 trains at about 1 s per batch on a laptop CPU |
| `patch`, `batch` | 256, 8 | 256 px at 8 nm is about 2 µm of tissue: enough context to tell the membrane from a cell membrane |
| `steps`, `lr` | 800, 1e-3 | About 15 min per training on 4 CPU cores. One-cycle learning-rate schedule |
| `pos_patch_fraction` | 0.6 | 60 % of patches are centred near the membrane, 40 % anywhere in tissue |
| `zoom` | (0.8, 1.25) | Random zoom per patch: robustness to the three magnifications |
| `tile_stride` | 192 | Prediction tiles of 256 px overlap by 64 px and are blended with a smooth window, so there are no seams |
| `hi`, `lo`, `min_len_nm` | 0.5, 0.3, 1000 | Post-processing start values; the CV re-tunes them on the validation image |

### `_build_net(p)`

Builds `smp.Unet(encoder, in_channels=3, classes=1)` and loads the torchvision ImageNet weights into its
encoder. If the download fails (offline), it prints a warning and trains from scratch instead of
crashing.

### `class UNetModel`

- `refit_after_tuning = False`: tells `cross_validate` not to train a second time after tuning. A
  U-Net training takes about 15 minutes, so the CV tests the model trained on 5 images and tuned on the
  6th, which keeps the whole CV at about 45 minutes.
- `__init__(p)`: if the CV passes classical `Params`, it converts them to `UNetParams`. It also sets
  PyTorch to use all CPU cores and fixes the random seed.
- `_inputs(img, px_nm)`: `_prepare` (8 nm + CLAHE), then `air_mask` and `context_features`, then
  stacks **image, distance to air, distance to dark bodies** as 3 normalised channels. Three channels
  also match the pretrained encoder's RGB input.
- `fit(images, px_nm, masks)`: prepares every image once, pads it (reflect) so that patches near the
  border work, then runs `steps` optimiser steps. Each step draws a batch with `_batch`, computes
  **BCE + soft Dice** loss (Dice keeps the 1 to 4 % membrane class from being ignored) and updates with
  AdamW. It prints the loss every 100 steps.
- `_batch(data, rng)`: for each of the 8 patches it picks a random training image, a random zoom, and a
  centre (60 % near the membrane, 40 % in tissue), crops and resizes it to 256 px, then applies a random
  90° rotation, a flip, and brightness, contrast and gamma jitter on the image channel only.
- `_predict_map(chans)`: tiles the whole image with overlapping 256 px windows (16 at a time), runs the
  network, and blends the tiles with a Hann window.
- `predict_proba` / `predict`: same as the classical model: smooth, then `postprocess`, then return the
  mask and probability on the **original image grid**.
- `save(path)` / `UNetModel.load(path)`: store and reload a trained model with its parameters.

### Training a final model and segmenting all 46 images (example)

```python
from bmseg.evaluate import load_annotated
from bmseg.io.nexus import NexusImageDataset
from bmseg.segment.unet import UNetModel, UNetParams

data = load_annotated("data/TEM_nxs_files")
model = UNetModel(UNetParams(hi=0.5, lo=0.3, min_len_nm=1000)).fit(*zip(*data.values()))
model.save("results/unet_all9.pt")

for im in NexusImageDataset("data/TEM_nxs_files").images:      # all 46 raw images
    mask, prob = model.predict(im.image, im.pixel_width_nm)
```

---

## 5. `src/bmseg/evaluate.py` and `scripts/run_cv.py` (the evaluation), in detail

**In general:** it answers "how well does the baseline work on images it has never seen?" It splits the
9 annotated images into 3 folds, trains on 2 folds, tunes on a validation image, tests on the third,
repeats three times, and writes one result row per image.

### Constants

- `FOLDS = ((5, 11, 17), (28, 26, 44), (38, 39, 46))`: the fixed split. **Grouped by image** (an image is
  never split between training and test, because its patches are strongly correlated) and **mixed by
  magnification** (each fold has images of different pixel sizes, so each test checks transfer across
  magnifications).
- `TUNE_GRID`: the post-processing values tried on the validation image: `hi` in {0.5, 0.6, 0.75},
  `lo` in {0.3, 0.4} and `min_len_nm` in {1000, 3000}.

### `make_folds(pixel_sizes, k=3)`

Builds the same kind of split automatically for any set of images. It sorts them by pixel size and deals
them round-robin into `k` folds. Use it when more annotated images arrive. `FOLDS` stays the reference
split for the current 9.

### `load_annotated(data_dir)`

1. Loads the folder with `NexusImageDataset`.
2. Maps each raw image to its number, taken from the file name.
3. For each annotation, takes the **raw** image as input (never the annotated copy), its
   `pixel_width_nm`, and the mask.
4. Checks that image and mask have the same shape, and warns if a raw image is missing.
5. Returns `{number: (image, pixel size in nm, mask)}`.

### `_score(mask, gt, px)`

Returns a dict with the F1, precision, recall and Dice for one image.

### `_tune(model, val, params)`

Computes the probability map of the validation image once, then tries every combination in `TUNE_GRID`
(skipping ones where `lo >= hi`). It keeps the combination with the best centre-line F1 and returns it.
Cheap, because the forest runs only once.

### `cross_validate(data, params, folds, tune=True, verbose=True, model_cls=BMBaseline)`

`model_cls` is any class with `fit`, `predict_proba` and `predict`: `BMBaseline`, `AutoContextBaseline`
or `UNetModel`. If the class sets `refit_after_tuning = False` (the U-Net), step 3 below is skipped and
the tuned model from step 2 is tested directly.

For each fold `k`:

1. `test` is that fold's images, and `train` is the 6 images of the other two folds.
2. If `tune` is set, it holds out the **last training image** as validation, fits a model on the other
   5, and tunes the thresholds on the validation image with `_tune`.
3. Refits the model on **all 6** training images with the tuned thresholds.
4. Predicts and scores each test image **once**, and stores a row: fold, image, pixel size, scores,
   thresholds.

The test images never influence any choice, so the scores are honest. Returns the list of rows.

### `summarise(rows)`

Mean F1, precision, recall and Dice over all images, plus the minimum and maximum F1 and the number of
images.

### `scripts/run_cv.py`

Takes the data folder from the command line (default `data/TEM_nxs_files`), runs `cross_validate`,
prints the summary, and writes `results/cv_<model>.csv`. `--model` takes `classical` (default),
`autocontext` (experiment, worse) or `unet` (about 45 min on 4 cores). `--out` sets another CSV path.

---

## 6. Current result and what it means

Both models, same 3-fold CV, same metric (centre-line F1 at 60 nm tolerance). Thresholds are tuned on the
validation image inside each fold, never on the test images. Full rows: `results/cv_classical.csv` and
`results/cv_unet.csv`.

| Test image (nm/px) | Fold | Classical v3 F1 | U-Net F1 | U-Net P | U-Net R |
| --- | --- | --- | --- | --- | --- |
| 05 (15.61) | 1 | 0.14 | 0.49 | 0.48 | 0.49 |
| 11 (5.51) | 1 | 0.23 | 0.70 | 0.81 | 0.62 |
| 17 (3.38) | 1 | 0.18 | 0.71 | 0.62 | 0.83 |
| 28 (5.51) | 2 | 0.35 | 0.52 | 0.79 | 0.38 |
| 26 (3.38) | 2 | 0.45 | 0.93 | 1.00 | 0.87 |
| 44 (3.38) | 2 | 0.39 | 0.92 | 0.96 | 0.89 |
| 38 (5.51) | 3 | 0.20 | 0.70 | 0.59 | 0.87 |
| 39 (5.51) | 3 | 0.12 | 0.78 | 0.78 | 0.78 |
| 46 (3.38) | 3 | 0.26 | 0.77 | 0.70 | 0.85 |
| **Mean** | | **0.27** (P 0.21, R 0.48) | **0.72** | **0.75** | **0.73** |

(The classical per-image column is the v2 run; v3 changes the mean from 0.26 to 0.27.)

- The U-Net wins on every image, and the gain is mostly precision (0.21 to 0.75). It sees the long-range
  shape that separates the membrane from other grey, band-like tissue, which a pixel classifier cannot.
- Pixel Dice is 0.55. That is lower than F1 because the masks were drawn with a 10 to 27 px brush, so the
  exact band width in the mask is partly brush, not biology. Measure thickness from the image profile
  across the predicted centre line, not from the mask width.
- Weakest cases: image 05 (only image at 15.6 nm/px, nothing similar in training) and image 28 (recall
  0.38; check visually whether the misses are faint membrane or annotation gaps).
- Training takes about 14 minutes per fold on 4 CPU cores (800 steps, batch 8, 256 px patches);
  the whole CV takes about 45 minutes.
- Part of the remaining false positives may be real membrane that was not annotated. Ask the Charité
  contact whether each mask marks every basal lamina in its image.

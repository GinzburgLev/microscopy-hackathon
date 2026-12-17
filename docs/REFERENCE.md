# Technical reference

This document collects the technical details: every script option and every function, together with the
reasons behind the main design choices. It is mainly meant for anyone who would like to change or extend
the code. For an overview of what to run and why, `docs/GUIDE.md` is the better starting point, and the
thickness method has its own notes in `docs/THICKNESS.md`.

---

## Part 1. The scripts in detail

### C1. `scripts/run_cv.py`

**In short:** this script estimates how well a model works on images it has not seen during training.

```bash
uv run python scripts/run_cv.py data/TEM_nxs_files --model unet
```

| Option | Default | Meaning |
| --- | --- | --- |
| `data_dir` | `data/TEM_nxs_files` | folder with the NeXus files |
| `--model` | `classical` | `classical`, `unet` or `autocontext` (experiment, worse than classical) |
| `--out` | `results/cv_<model>.csv` | CSV with one row per test image |
| `--checkpoint-dir` | `checkpoints/<model>` beside the CSV | where the 3 fold models are saved |

It loads the 9 annotated pairs (`load_annotated`), runs `cross_validate` (section D5), prints one block per
fold and a summary line, writes the CSV and saves each fold's model. Columns: fold, image, pixel size,
`f1`, `precision`, `recall`, `dice`, `f1_at_30nm` ... `f1_at_500nm`, and the thresholds chosen.
You rarely need to call it directly: `predict_from_checkpoints.py` runs it when fold models are missing.

### C2. `scripts/train_final.py`

**In short:** this script trains the U-Net once on all 9 annotated images. While the cross-validation
tells us how good the method is, this model is the one we use for the actual predictions. Since no unseen
annotated image is left to test it on, it does not have a test score of its own, and the cross-validation
score is the best estimate of its quality.

```bash
uv run python scripts/train_final.py data/TEM_nxs_files [--out results/models/unet_final.pt] [--steps 800]
```

1. Loads the 9 pairs and prints their pixel sizes.
2. `UNetModel(UNetParams(steps=...)).fit(images, px, masks)`: same training as in the CV (8 nm grid,
   3 input channels, random 256 px patches with rotation, flips and contrast jitter, loss printed every
   100 steps; the loss falls from about 1.05 to about 0.6 and bounces by ±0.1 between prints).
3. `model.save()` writes the weights and all parameters, including the thresholds `hi=0.5`, `lo=0.3`,
   `min_len_nm=1000` that all CV folds chose.

In everyday use there is no need to call it directly, because `predict_from_checkpoints.py` trains the
final model itself when it is missing. It comes in handy for deliberate retraining, for example with more
steps or under a different output name.

### C3. `scripts/predict_from_checkpoints.py`

**In short:** this script uses the trained models to produce masks for all 46 images, for several model
sets side by side. If some of the models do not exist yet, it creates them first.

```bash
uv run python scripts/predict_from_checkpoints.py data/TEM_nxs_files                     # U-Net: everything
uv run python scripts/predict_from_checkpoints.py data/TEM_nxs_files --sets final        # only the final model
uv run python scripts/predict_from_checkpoints.py data/TEM_nxs_files --model classical   # classical folds + average
uv run python scripts/predict_from_checkpoints.py data/TEM_nxs_files --checkpoints a.pt b.pt   # any files
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--model` | `unet` | which CV checkpoints and output folder |
| `--sets` | `folds average final` | which sets to produce |
| `--checkpoint-dir` | `results/checkpoints/<model>` | fold models |
| `--final` | `results/models/unet_final.pt` | final model (U-Net only) |
| `--checkpoints` | none | explicit files instead of the sets; several are averaged; output set `custom` |
| `--out` | `results/predictions/<model>` | output root |
| `--images` | all | only these image numbers, e.g. `--images 5 26` |
| `--no-train` | off | skips training; sets whose models are missing are left out |

The model sets:

| Set | Model | Most useful for |
| --- | --- | --- |
| `fold_01..03` | each CV fold model alone (trained on 5 images) | comparing folds, as the earlier script did |
| `average` | the 3 fold models' probability maps averaged, then post-processed once | an ensemble; its `fold_agreement` column flags unreliable images |
| `final` | the model trained on all 9 images | **the main input for the measurements** |

Steps per run: `train_missing` (CV and/or final training if needed, unless `--no-train`), then
`collect_sets`, then for each image: one `predict_proba` per model (fold models are reused for the
average), `finish` (post-process and resize back to the raw size, exactly as `model.predict`), save PNG
mask and overlay, save `.npy` mask and probability for `average`/`final`/`custom`, and one summary row.

Summary columns: `pixel_nm`, `annotated`, `mask_area_um2`, `pieces` (connected parts of the mask),
`mean_prob_in_mask`, `f1_vs_annotation` and `fold_agreement`. Two of these deserve a short explanation.
`f1_vs_annotation` is only available for the 9 annotated images, and it tends to look better than it
really is, because these images were part of the training data; the cross-validation score is the more
reliable number to report. `fold_agreement` (only in the average set) is the mean overlap (IoU) between
the 3 fold masks. Because the membrane is so thin, this value is generally low, so it works best for
ranking images rather than as an absolute measure.

So far we have found it helpful to look more closely at every image with `fold_agreement < 0.35` or a pixel size of 12 nm or more
(training covers only 3.38, 5.51 and 15.61 nm/px; the 46 images span 2.55 to 25.73 nm/px).

A small safety note: loading a `.pkl` checkpoint runs Python code, so it is best to load only files from our own runs.

### C4. `scripts/tolerance_curve.py`

**In short:** this script shows whether the lines a model draws lie *on* the membrane or only *near* it.

```bash
uv run python scripts/tolerance_curve.py data/TEM_nxs_files --models unet classical
```

Options: `--models` (default `unet classical`), `--checkpoint-root` (default `results/checkpoints`),
`--tolerances` (default 30 60 120 250 500 nm), `--out` (default `results/tolerance_curve.csv`).

For each model it loads `fold_01..03` and scores each annotated image only with the fold model that did
not train on it (fold `k` tested `FOLDS[k-1]`), so the numbers are as honest as the CV. It computes
centre-line F1, precision and recall at each tolerance, writes one CSV row per model × image × tolerance,
prints the means, and plots the curves (`.png` next to the CSV; matplotlib is a dependency now).

How to read a curve: if it is already high at 30-60 nm and stays fairly flat, the line lies on the
membrane. If it starts low and climbs steeply, the model found the right region but not the exact
position. If it is still low at 500 nm, parts of the membrane were missed or extra structures were added.

### C5. `scripts/dataset_to_pictures.py`

Exports every raw image as `data/TEM_source_images/tem_NN.png` and every annotation as
`tem_NN_annotated.png`. The `_annotated` files are the **black-and-white masks**, not the micrographs with
the drawing. No arguments; paths are fixed, so run it from the repository root. The output folder is
git-ignored.

### C6. `scripts/download_data.sh`

Downloads the 9 annotated pairs (18 files) from the NOMAD API into `data/TEM_nxs_files/` and skips files
that already exist.

### C7. `src/bmseg/masked_image_analysis.py` (thickness and continuity)

**In short:** this module measures how thick the membrane is and how continuous it is, using the raw image, along
the centre line of a mask. Full reference: `docs/THICKNESS.md`.

```bash
uv run python -m bmseg.masked_image_analysis
```

No command-line options: everything is in `src/bmseg/masked_image_analysis.json` (paths relative to the
JSON file: `data_dir`, `output_dir = results/thickness`, `show`, plus `sampling`, `tracking` and
`annotation_continuity` settings).
`excluded_image_ids` skips integer image IDs before analysis (default overview
IDs: 1, 5, 10, 32, 33, 40, 41); omit it or use `[]` to disable exclusions.

1. **Centre line:** skeletonises the mask; disconnected paths are handled separately.
2. **Profiles:** every `sampling.spacing_nm` (40 nm) along the line, samples an intensity profile
   perpendicular to it (±`half_length_nm`), averaged along the tangent.
3. **Thickness:** finds both membrane boundaries jointly along the whole path by dynamic programming
   (strong gradients, smooth boundary motion, centred on the line, soft penalty on width). The mask fixes
   only position and direction, never the width, so the brush width of the annotation does not leak in.
   Each profile gets a status; only well-supported widths enter the statistics.
4. **Continuity:** measures the length of each mask fragment, joins fragments whose ends are within
   `connection_distance_nm` (100 nm), and reports gaps and lengths with and without bridges; fragments
   touching the image edge are flagged as censored.
5. **Outputs:** per image `Os80_IIb_NN_thickness_tracked.csv` and `.png` (4-panel report), plus
   `thickness_summary.json`, `thickness_comparison.png`, and standalone panel (b)
   `thickness_width_comparison.png` for selected images.

At the moment, it reads masks from `dataset.annotations`, i.e. the 9 hand-drawn masks. To measure
the 46 predicted images, it would need an option to read masks from
`results/predictions/unet/final/Os80_IIb_NN_mask.npy` (same size as the raw image, so the rest works
unchanged). Running it on the 9 annotated images with both the hand-drawn and the predicted masks is also
the check that the predicted masks give the same thickness.

---

# Part 2. The modules in detail

## D1. The data facts behind the design

These were checked on the 9 annotated images and drive most of the choices below.

| Fact | Consequence |
| --- | --- |
| The 9 annotated images have three magnifications: 15.61 nm/px (05), 5.51 nm/px (11, 28, 38, 39), 3.38 nm/px (17, 26, 44, 46). All 46 images span nine: 2.55 to 25.73 nm/px | Every size is set in nm and converted per image. Folds mix magnifications. Images far from the training sizes (12 nm/px and coarser) need checking |
| Raw and annotated images line up pixel for pixel. The mean difference outside the mask is about 1 grey level | The raw image is the input and the annotated file gives only the mask |
| The annotation was burnt into the annotated image, so the texture inside the mask is altered | We train on the original image instead of `event1` of the `_Basallamina` file |
| At full resolution the basal lamina is a smooth, medium-grey band between two dark cell membranes, often lighter than the cytoplasm | A "dark line" filter does not work here (tested: F1 0.06), so the models need to learn texture and context |
| The membrane covers only 1 to 4 % of each image | Balanced sampling and class weights |
| The masks were drawn with brushes 10 to 27 px wide | Main metric: centre-line F1 with a tolerance, not pixel Dice |

---

## D2. `src/bmseg/io/nexus.py` (the loader, formerly `nexus_image_dataset.py`), in detail

**In short:** it opens one NeXus file, returns the image (or mask) as a numpy array, converts the axis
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

`NexusImageDataset(data_dir="data/TEM_nxs_files")` loads a whole folder.

- Raises `FileNotFoundError` if the folder does not exist.
- `images`: a dict `{image number: NexusImage(event=1)}` for every file named `Os80_IIb_??.nxs` (raw
  images only). `images[5]` is image 05.
- `annotations`: a dict `{image number: NexusImage(event=2)}` for every file matching
  `Os80_IIb_??_*mina.nxs`. The number comes from the file name (`Os80_IIb_05_...` gives 5).

`save_png(path)` on any `NexusImage` writes it via `bmseg.io.utils.numpy_to_png`. For a PNG export of the
whole folder use `scripts/dataset_to_pictures.py` (section C5).

---

## D3. `src/bmseg/segment/classical.py` and `src/bmseg/postprocess.py` (the model), in detail

**In short:** this is a pixel classifier in the style of ilastik.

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
| `work_px_nm` | 8.0 | Working pixel size. Images finer than 8 nm are downsampled; coarser ones (15.6 nm) are left as they are rather than upsampled. This makes features comparable across magnifications and makes the 3.38 nm images about 5 times faster to process |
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
| `neg_tissue_only` | False | `True` would leave air out of the negative examples. When we tried this, F1 dropped to 0.16, because the model then started to mark air |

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

## D4. `src/bmseg/segment/unet.py` (the U-Net), in detail

**In short:** this is a U-Net with a ResNet18 encoder pretrained on ImageNet. It reuses the classical model's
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

### Using a trained U-Net from Python

`scripts/train_final.py` and `scripts/predict_from_checkpoints.py` do this for you. By hand:

```python
from bmseg.io.nexus import NexusImageDataset
from bmseg.segment.unet import UNetModel

model = UNetModel.load("results/models/unet_final.pt")
for n, im in NexusImageDataset("data/TEM_nxs_files").images.items():   # all 46 raw images
    mask, prob = model.predict(im.image, im.pixel_width_nm)            # both at the raw image size
```

---

## D5. `src/bmseg/evaluate.py` (the evaluation), in detail

**In short:** this module answers the question "how well does a model work on images it has not seen?" It splits the
9 annotated images into 3 folds, trains on 2 folds, tunes on a validation image, tests on the third,
repeats three times, and writes one result row per image.

### Constants

- `FOLDS = ((5, 11, 17), (28, 26, 44), (38, 39, 46))`: the fixed split. **Grouped by image** (an image is
  never split between training and test, because its patches are strongly correlated) and **mixed by
  magnification** (each fold has images of different pixel sizes, so each test checks transfer across
  magnifications).
- `TOLERANCES_NM = (30, 60, 120, 250, 500)`: the extra centre-line tolerances reported in every CV row
  (`f1_at_30nm` ... `f1_at_500nm`); 60 nm stays the main metric.
- `TUNE_GRID`: the post-processing values tried on the validation image: `hi` in {0.5, 0.6, 0.75},
  `lo` in {0.3, 0.4} and `min_len_nm` in {1000, 3000}.

### `make_folds(pixel_sizes, k=3)`

Builds the same kind of split automatically for any set of images. It sorts them by pixel size and deals
them round-robin into `k` folds. It will be useful once more annotated images become available. `FOLDS` stays the reference
split for the current 9.

### `load_annotated(data_dir)`

1. Loads the folder with `NexusImageDataset`.
2. Maps each raw image to its number, taken from the file name.
3. For each annotation, takes the **raw** image as input rather than the annotated copy, its
   `pixel_width_nm`, and the mask.
4. Checks that image and mask have the same shape, and warns if a raw image is missing.
5. Returns `{number: (image, pixel size in nm, mask)}`.

### `tolerance_scores(mask, gt, px, tolerances=TOLERANCES_NM)`

Centre-line F1 at each tolerance, as `{"f1_at_30nm": ..., ...}`.

### `_score(mask, gt, px)`

Returns a dict with the F1, precision, recall and Dice for one image, plus `tolerance_scores`.

### `save_checkpoint(model, checkpoint_dir, fold)`

Saves a fold's fitted model as `fold_0K.pt` (models with a `save` method: the U-Net) or `fold_0K.pkl`
(pickled: the classical models). It writes to a temporary file first, so that an interrupted run does not leave a half-written
checkpoint.

### `_tune(model, val, params)`

Computes the probability map of the validation image once, then tries every combination in `TUNE_GRID`
(skipping ones where `lo >= hi`). It keeps the combination with the best centre-line F1 and returns it.
Cheap, because the forest runs only once.

### `cross_validate(data, params, folds, tune=True, verbose=True, model_cls=BMBaseline, checkpoint_dir=None)`

`model_cls` is any class with `fit`, `predict_proba` and `predict`: `BMBaseline`, `AutoContextBaseline`
or `UNetModel`. If the class sets `refit_after_tuning = False` (the U-Net), step 3 below is skipped and
the tuned model from step 2 is tested directly.

For each fold `k`:

1. `test` is that fold's images, and `train` is the 6 images of the other two folds.
2. If `tune` is set, it holds out the **last training image** as validation, fits a model on the other
   5, and tunes the thresholds on the validation image with `_tune`.
3. Refits the model on **all 6** training images with the tuned thresholds.
4. If `checkpoint_dir` is set, saves the model with `save_checkpoint`.
5. Predicts and scores each test image **once**, and stores a row: fold, image, pixel size, scores,
   thresholds.

Since the test images do not influence any of the choices, the scores are a fair estimate. Returns the list of rows.

### `summarise(rows)`

Mean F1, precision, recall and Dice over all images, plus the minimum and maximum F1 and the number of
images.

The command-line wrapper is `scripts/run_cv.py` (section C1).

---

# A guide to the pipeline

This guide walks through what the project does, how to run it, and what each script is for. It is meant
to be readable without any knowledge of the code. If you are interested in the individual functions,
you can find them in `docs/REFERENCE.md`, but you will not need that file to run anything.

---

## 1. The idea in five steps

Our goal is to find the basement membrane in electron-microscope (TEM) images of lung tissue, and then
to measure how thick it is and where it is interrupted. We have 46 images, and in 9 of them experts have
drawn the membrane by hand. The pipeline builds on these 9 examples:

1. **Reading the images.** The images are stored as NeXus files (`.nxs`) in `data/TEM_nxs_files/`.
2. **Teaching two models** to recognise the membrane from the 9 hand-drawn examples:
   - a **classical model**, which is quick and simple and serves as our baseline;
   - a **U-Net**, a neural network that turns out to work much better.
3. **Testing both models fairly**, so that every image is checked by a model that has not seen it before.
4. **Drawing the membrane on all 46 images** with the U-Net.
5. **Measuring** the thickness and the gaps along the membrane that was found.

---

## 2. Getting started

All commands are meant to be run from the main folder of the repository.

The dependencies only need to be installed once:

```bash
uv sync --extra dev --extra unet
```

After that, these four commands produce all of the results. Since the first one takes a few hours, it is
a good idea to run it in the background, as described in section 4.

```bash
uv run python scripts/predict_from_checkpoints.py data/TEM_nxs_files                     # U-Net
uv run python scripts/predict_from_checkpoints.py data/TEM_nxs_files --model classical   # classical model
uv run python scripts/tolerance_curve.py data/TEM_nxs_files --models unet classical      # comparison plot
uv run python -m bmseg.masked_image_analysis                                             # thickness
```

Everything is saved in the `results/` folder.

---

## 3. What each script does

For each script, we describe what it is for, what it needs, what it produces, and roughly how long it
takes on a laptop.

### `predict_from_checkpoints.py`, the main script

**What it is for:** this script draws the membrane on all 46 images. If the trained models do not exist
yet, it trains them first, so in practice this single command takes care of all the segmentation work.

**What it needs:** only the data folder.

**What it produces:** one folder per model set in `results/predictions/unet/`:

| Folder | Which model drew the masks | When it is useful |
| --- | --- | --- |
| `final/` | one U-Net trained on all 9 examples | this is the one we use for the measurements |
| `average/` | the three test models combined | helpful for spotting images where the models disagree |
| `fold_01/`, `fold_02/`, `fold_03/` | each of the three test models on its own | mainly for comparing the models |

Each folder contains, for every image:
- `..._overlay.png`, the image with the membrane outlined in red. This is usually the best place to start
  looking.
- `..._mask.png`, the membrane in black and white.
- `..._mask.npy` and `..._prob.npy`, the same information as data files for the measurement step. These
  are only saved in `final/` and `average/`.
- `summary.csv`, with one line per image describing the area found, the number of separate pieces and
  how confident the model was.

**How long it takes:** about 2 to 2.5 hours the first time, because four models need to be trained.
Later runs take around 30 minutes.

**Options that can be handy:**
- `--model classical` does the same for the classical model.
- `--sets final` creates only the `final/` folder.
- `--images 5 26` processes only selected images, which is nice for a quick test.

### `tolerance_curve.py`, the comparison plot

**What it is for:** this plot shows how much more precise the U-Net is than the classical model.

**What it needs:** the test models of both models, which `predict_from_checkpoints.py` creates.

**What it produces:** `results/tolerance_curve.png` and `results/tolerance_curve.csv`.

**How long it takes:** about 15 minutes.

### `masked_image_analysis`, the measurements

It is run with `python -m bmseg.masked_image_analysis`.

**What it is for:** it measures the thickness of the membrane along its whole length, directly from the
brightness of the image, and identifies the places where the membrane is interrupted.

**What it needs:** the hand-drawn masks. Its settings live in `src/bmseg/masked_image_analysis.json`.

**What it produces:** in `results/thickness/`, a report picture and a table for each image, as well as a
summary covering all images.

**How long it takes:** a few minutes.

At the moment it measures the 9 hand-drawn images. Extending it to read the U-Net masks in
`results/predictions/unet/final/` would allow us to measure all 46 images.

### `run_cv.py`, testing a model (optional)

**What it is for:** it tests one model on the 9 hand-drawn images, making sure that each image is checked
by a model that has not seen it. `predict_from_checkpoints.py` already runs this step whenever it is
needed, so it is rarely necessary to call it directly.

**What it produces:** `results/cv_unet.csv` or `results/cv_classical.csv` with the scores for each image,
and the three test models in `results/checkpoints/`.

**How long it takes:** about 1.5 hours for the U-Net and about 10 minutes for the classical model.

### `train_final.py`, training the final U-Net (optional)

**What it is for:** it trains one U-Net on all 9 examples. `predict_from_checkpoints.py` also does this
when needed, so this script is mostly useful for retraining on purpose, for example with more training
steps (`--steps 1500`).

**What it produces:** `results/models/unet_final.pt`.

**How long it takes:** about 30 minutes.

### Small helpers

- `dataset_to_pictures.py` saves all images and hand-drawn masks as PNG files in
  `data/TEM_source_images/`, which makes them easy to browse.
- `download_data.sh` downloads the 9 hand-drawn examples from NOMAD, in case the `data/` folder is empty.

---

## 4. Running long jobs in the background (Ubuntu)

Because training can take a few hours, it is convenient to start it in the background. This way it keeps
running even if the terminal is closed, and the laptop does not go to sleep in the meantime:

```bash
mkdir -p results/logs
nohup systemd-inhibit --what=idle:sleep --why="training" \
  uv run python scripts/predict_from_checkpoints.py data/TEM_nxs_files \
  > results/logs/unet.log 2>&1 &
```

- Progress can be followed with `tail -f results/logs/unet.log`. Pressing Ctrl+C there only stops the
  viewing; the job itself keeps running.
- `pgrep -fl predict_from_checkpoints` shows whether the job is still running.
- It works best to run one training job at a time. Two jobs share the processor, and both become much
  slower.

---

## 5. Results

**How well the models find the membrane.** The score runs from 0 to 1, where higher is better, and each
image was tested with a model that had not seen it:

| | Classical model | U-Net |
| --- | --- | --- |
| Average score (F1) | 0.27 | 0.66 to 0.72 |
| Best image | 0.48 | 0.93 |
| Most difficult image | 0.11 | 0.46 |

The U-Net does better on every one of the 9 images. The two U-Net numbers come from two separate
training runs; training on a laptop processor is not perfectly repeatable, so some variation is
expected.

**Why this matters for the measurements.** The comparison plot shows that the line the U-Net draws lies
on the membrane itself, whereas the classical model's line mostly lies close to it. This extra precision
is what makes the U-Net masks suitable for measuring thickness.

**Images that are worth a look by eye** before relying on their numbers:
- **01, 05, 10, 32, 33, 40 and 41** were taken much further zoomed out than the training examples, and
  the membrane found in them tends to break into many small pieces.
- **12, 13, 14, 15, 29 and 30** are the images where the three test models agree the least.

---

## 6. Glossary

| Word | What we mean by it |
| --- | --- |
| **Mask** | a black-and-white image that is white where the membrane is and black elsewhere |
| **Probability map** | similar to a mask, but each pixel holds how sure the model is (from 0 to 1) that the membrane is there |
| **Overlay** | the microscope image with the outline of the mask drawn on top in red |
| **Classical model** | a simple model (a random forest) that judges each pixel together with its close neighbourhood |
| **U-Net** | a neural network that looks at larger parts of the image at once, so it can recognise the long, thin shape of the membrane |
| **Training** | showing a model the hand-drawn examples so that it learns what the membrane looks like |
| **Cross-validation (CV)** | our way of testing fairly: the 9 examples are split into 3 groups, the model is trained on 2 groups and tested on the third, and this is repeated 3 times |
| **Fold** | one of these 3 rounds; the "fold 1 model" is the model trained for round 1 |
| **Checkpoint** | a saved, trained model (`.pt` for the U-Net, `.pkl` for the classical model) |
| **Final model** | the U-Net trained on all 9 examples, which we use for the actual predictions |
| **F1 score** | a measure of how well the line found by the model matches the hand-drawn line, from 0 (no match) to 1 (perfect match) |
| **Tolerance** | how far (in nm) a found line may be from the hand-drawn line and still count as correct; our main score uses 60 nm |
| **Pixel size** | how many nanometres one pixel covers, which differs between images (from 2.55 to 25.73 nm) |
| **Fold agreement** | how closely the 3 test models agree on an image, from 0 to 1; a low value suggests that the image deserves a closer look |
| **NeXus (`.nxs`)** | the file format in which the microscope images are stored |

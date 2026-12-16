"""Metrics and cross-validation for basal-lamina segmentation (MLM challenge 1.12): bmseg.evaluate

Design: 3 folds, grouped by image (no image is split between train and test, since neighbouring
patches of one image are strongly correlated) and mixed by magnification (each fold holds images of
different pixel sizes, so every test fold checks that the method transfers across magnifications).

Inside each fold, one training image is held out as a validation image. The post-processing
thresholds are tuned on it, never on the test fold. The model is then refitted on all training images
and scored once on the test fold. Each annotated image is therefore tested exactly once.

Run it with: python scripts/run_cv.py data/TEM_nxs_files
"""
from __future__ import annotations

import itertools
import pickle
import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from skimage import transform

from scipy import ndimage as ndi
from skimage import morphology

from bmseg.io.nexus import NexusImageDataset
from bmseg.postprocess import postprocess
from bmseg.segment.classical import BMBaseline, Params

# 05: 15.61 nm/px | 11, 28, 38, 39: 5.51 nm/px | 17, 26, 44, 46: 3.38 nm/px
FOLDS: tuple[tuple[int, ...], ...] = ((5, 11, 17), (28, 26, 44), (38, 39, 46))

# centre-line tolerances reported besides the main one (60 nm): how far off the hand-drawn line are the misses?
TOLERANCES_NM: tuple[float, ...] = (30.0, 60.0, 120.0, 250.0, 500.0)

# post-processing values tried on the validation image of each fold
TUNE_GRID = {"hi": (0.5, 0.6, 0.75), "lo": (0.3, 0.4), "min_len_nm": (1000.0, 3000.0)}


def make_folds(pixel_sizes: dict[int, float], k: int = 3) -> list[list[int]]:
    """Grouped, magnification-mixed folds for any set of images: sort by pixel size, deal round-robin.
    Use this when more annotated images arrive; FOLDS is the fixed split for the current 9."""
    order = sorted(pixel_sizes, key=lambda n: (-round(pixel_sizes[n], 2), n))
    folds = [[] for _ in range(k)]
    for i, n in enumerate(order):
        folds[i % k].append(n)
    return folds


def load_annotated(data_dir: str | Path) -> dict[int, tuple[np.ndarray, float, np.ndarray]]:
    """{image number: (raw image, pixel size in nm, basal-lamina mask)} for every annotated image.
    The raw image (event1 of Os80_IIb_NN.nxs) is used as input, never the annotated copy, whose
    texture inside the mask was altered by the annotation."""
    ds = NexusImageDataset(data_dir)
    raw = ds.images
    out = {}
    for n, ann in sorted(ds.annotations.items()):
        if n not in raw:
            print(f"warning: no raw image for annotation {n}, skipped")
            continue
        im = raw[n]
        if im.image.shape != ann.image.shape:
            raise ValueError(f"image {n}: raw {im.image.shape} and mask {ann.image.shape} differ")
        out[n] = (im.image, im.pixel_width_nm, ann.image.astype(bool))
    return out


def centreline_f1(pred, gt, px_nm, tol_nm=60.0):
    """F1 of centre lines with a distance tolerance: robust to the hand-drawn brush width."""
    sp, sg = morphology.skeletonize(pred), morphology.skeletonize(gt)
    if sp.sum() == 0 or sg.sum() == 0:
        return 0.0, 0.0, 0.0
    t = tol_nm / px_nm
    prec = float((ndi.distance_transform_edt(~sg)[sp] <= t).mean())
    rec = float((ndi.distance_transform_edt(~sp)[sg] <= t).mean())
    return 2 * prec * rec / (prec + rec + 1e-9), prec, rec


def dice(a, b):
    return float(2 * (a & b).sum() / (a.sum() + b.sum() + 1e-9))


def tolerance_scores(mask, gt, px, tolerances=TOLERANCES_NM):
    """{"f1_at_120nm": ..., ...}: centre-line F1 at several tolerances, for the tolerance curve."""
    return {f"f1_at_{t:g}nm": centreline_f1(mask, gt, px, t)[0] for t in tolerances}


def _score(mask, gt, px):
    f1, prec, rec = centreline_f1(mask, gt, px)
    return {"f1": f1, "precision": prec, "recall": rec, "dice": dice(mask, gt), **tolerance_scores(mask, gt, px)}


def _tune(model, val, params):
    """Pick post-processing thresholds that maximise centre-line F1 on the validation image."""
    img, px, gt = val
    prob, wpx, scale = model.predict_proba(img, px)
    best, best_f1 = params, -1.0
    for hi, lo, ml in itertools.product(*TUNE_GRID.values()):
        if lo >= hi:
            continue
        p = replace(params, hi=hi, lo=lo, min_len_nm=ml)
        m = postprocess(prob, wpx, p)
        if scale < 1.0:
            m = transform.resize(m.astype(np.float32), img.shape, order=0) > 0.5
        f1 = centreline_f1(m, gt, px)[0]
        if f1 > best_f1:
            best, best_f1 = p, f1
    return best, best_f1


def save_checkpoint(model, checkpoint_dir: str | Path, fold: int) -> Path:
    """Save the fitted model for one fold and return the checkpoint path."""
    directory = Path(checkpoint_dir)
    directory.mkdir(parents=True, exist_ok=True)
    save = getattr(model, "save", None)
    suffix = ".pt" if callable(save) else ".pkl"
    path = directory / f"fold_{fold:02d}{suffix}"
    with TemporaryDirectory(dir=directory) as tmp:
        pending = Path(tmp) / path.name
        if callable(save):
            save(pending)
        else:
            with pending.open("wb") as file:
                pickle.dump(model, file, protocol=pickle.HIGHEST_PROTOCOL)
        pending.replace(path)
    return path


def cross_validate(data, params: Params = Params(), folds=FOLDS, tune: bool = True, verbose=True,
                   model_cls=BMBaseline, *, checkpoint_dir: str | Path | None = None):
    """Returns a list of per-image result rows. model_cls: any class with model_cls(params),
    .fit(images, px_nm, masks), .predict_proba(img, px_nm) and .predict(img, px_nm).
    If checkpoint_dir is set, save the fitted model used to score each fold."""
    rows = []
    for k, test in enumerate(folds):
        train = [n for f in folds if f is not test for n in f if n in data]
        test = [n for n in test if n in data]
        p = params
        t0 = time.time()
        if tune:
            val = train[-1]                       # deterministic: the last training image
            fit_ids = [n for n in train if n != val]
            m = model_cls(p).fit(*zip(*[data[n] for n in fit_ids]))
            p, vf1 = _tune(m, data[val], p)
            if verbose:
                print(f"fold {k + 1}: validation image {val:02d}, F1 {vf1:.2f} with "
                      f"hi={p.hi} lo={p.lo} min_len_nm={p.min_len_nm:g}", flush=True)
        if tune and not getattr(model_cls, "refit_after_tuning", True):
            m.p = replace(m.p, hi=p.hi, lo=p.lo, min_len_nm=p.min_len_nm)
            model = m                             # slow models (U-Net): test the tuned model as is
        else:
            model = model_cls(p).fit(*zip(*[data[n] for n in train]))
        if checkpoint_dir is not None:
            checkpoint = save_checkpoint(model, checkpoint_dir, k + 1)
            if verbose:
                print(f"  saved checkpoint {checkpoint}", flush=True)
        for n in test:
            img, px, gt = data[n]
            mask, _ = model.predict(img, px)
            row = {"fold": k + 1, "image": f"{n:02d}", "pixel_nm": round(px, 2), **_score(mask, gt, px),
                   "hi": p.hi, "lo": p.lo, "min_len_nm": p.min_len_nm}
            rows.append(row)
            if verbose:
                print(f"  test {n:02d} ({px:5.2f} nm/px): F1 {row['f1']:.2f}  P {row['precision']:.2f}  "
                      f"R {row['recall']:.2f}  Dice {row['dice']:.2f}", flush=True)
        if verbose:
            print(f"  fold time {time.time() - t0:.0f} s", flush=True)
    return rows


def summarise(rows):
    a = {key: np.array([r[key] for r in rows]) for key in ("f1", "precision", "recall", "dice")}
    return {f"{key}_mean": float(v.mean()) for key, v in a.items()} | {
        "f1_min": float(a["f1"].min()), "f1_max": float(a["f1"].max()), "n_images": len(rows)}

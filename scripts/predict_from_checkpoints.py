"""Segment every raw TEM image with saved models: each CV fold, the fold average, and the final model.

    uv run python scripts/predict_from_checkpoints.py data/TEM_nxs_files                    # U-Net, everything found
    uv run python scripts/predict_from_checkpoints.py data/TEM_nxs_files --sets final       # only the final model
    uv run python scripts/predict_from_checkpoints.py data/TEM_nxs_files --model classical  # classical CV folds
    uv run python scripts/predict_from_checkpoints.py data/TEM_nxs_files --checkpoints a.pt b.pt   # any files

Where the models come from:
    folds    every fold_*.pt / fold_*.pkl in --checkpoint-dir (default results/checkpoints/<model>, from run_cv.py)
    average  the fold models' probability maps averaged, then post-processed once (no extra model runs)
    final    --final (default results/models/unet_final.pt, from train_final.py; U-Net only)
    custom   the files given with --checkpoints (averaged if more than one); replaces the three above
Missing checkpoints are created first (turn this off with --no-train):
    folds / average missing  -> runs the 3-fold CV with checkpoints, as run_cv.py does; also writes
                                results/cv_<model>.csv (U-Net about 45-90 min on a laptop, classical about 10 min)
    final missing (U-Net)    -> trains on all 9 annotated images, as train_final.py does (about 15-30 min)
With --no-train, sets whose checkpoints are missing are skipped with a note.

Output, one folder per set, results/predictions/<model>/<set>/ with <set> = fold_01, fold_02, ..., average, final:
    Os80_IIb_NN_mask.png      black/white mask at the raw image size (as the original script wrote)
    Os80_IIb_NN_overlay.png   raw image (1024 px) with the mask outline in red, for visual checks
    Os80_IIb_NN_mask.npy      bool mask             } only for average, final and custom:
    Os80_IIb_NN_prob.npy      float16 probability   } the inputs for the measurement step
    summary.csv               one row per image
and results/predictions/<model>/summary_all.csv with every image x set, to compare them.

Summary columns: pixel size, mask area (um2), pieces, mean probability inside the mask, F1 against the
annotation for the 9 annotated images (optimistic for final: it trained on them; honest for a fold only on
that fold's test images), and for the average set fold_agreement = mean IoU between the fold masks
(low = the folds disagree, check that image).

Checkpoints: .pt = U-Net (UNetModel.save), .pkl = classical model pickled by run_cv.py. Only load .pkl files
from your own runs: unpickling runs code.
"""
import argparse
import csv
import pickle
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage import transform

from bmseg.evaluate import centreline_f1, cross_validate, load_annotated, summarise
from bmseg.io.nexus import NexusImageDataset
from bmseg.io.utils import numpy_to_png
from bmseg.postprocess import postprocess

NPY_SETS = ("average", "final", "custom")


def load_model(checkpoint: Path):
    if checkpoint.suffix == ".pt":
        from bmseg.segment.unet import UNetModel          # imported lazily: needs torch
        return UNetModel.load(checkpoint)
    with checkpoint.open("rb") as file:
        return pickle.load(file)


def finish(prob, wpx, scale, shape, p):
    """Same as model.predict() after predict_proba(): post-process on the working grid, back to raw size."""
    mask = postprocess(prob, wpx, p)
    if scale < 1.0:
        mask = transform.resize(mask.astype(np.float32), shape, order=0) > 0.5
        prob = transform.resize(prob, shape, order=1)
    return mask, prob


def overlay(img, mask, size=1024):
    """Grey image with the mask outline in red, downsampled to `size` px."""
    lo, hi = np.percentile(img, (1, 99))
    g = np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    g = np.array(Image.fromarray(g).resize((size, size), Image.BILINEAR))
    m = np.array(Image.fromarray(mask.astype(np.uint8) * 255).resize((size, size), Image.NEAREST)) > 0
    edge = m & ~ndi.binary_erosion(m, iterations=2)
    rgb = np.stack([g, g, g], -1)
    rgb[edge] = (230, 30, 30)
    return Image.fromarray(rgb)


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)


def model_class(name):
    if name == "unet":
        from bmseg.segment.unet import UNetModel          # imported lazily: needs torch
        return UNetModel
    from bmseg.segment.classical import AutoContextBaseline, BMBaseline
    return {"classical": BMBaseline, "autocontext": AutoContextBaseline}[name]


def train_missing(a):
    """Create the checkpoints the requested sets need and do not have yet."""
    folds = list(a.checkpoint_dir.glob("fold_*.pt")) + list(a.checkpoint_dir.glob("fold_*.pkl"))
    need_cv = bool({"folds", "average"} & set(a.sets)) and not folds
    need_final = "final" in a.sets and not a.final.is_file()
    if not (need_cv or need_final):
        return
    from bmseg.segment.classical import Params
    data = load_annotated(a.data_dir)
    if need_cv:
        print(f"no fold checkpoints in {a.checkpoint_dir}: running the 3-fold CV for {a.model} first", flush=True)
        rows = cross_validate(data, Params(), model_cls=model_class(a.model), checkpoint_dir=a.checkpoint_dir)
        s = summarise(rows)
        cv_csv = Path("results") / f"cv_{a.model}.csv"
        cv_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(cv_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"CV over {s['n_images']} images: centre-line F1 {s['f1_mean']:.2f} "
              f"(range {s['f1_min']:.2f}-{s['f1_max']:.2f}); wrote {cv_csv}", flush=True)
    if need_final:
        from bmseg.segment.unet import UNetModel, UNetParams
        print(f"no final model at {a.final}: training the U-Net on all {len(data)} annotated images first", flush=True)
        images, px, masks = zip(*data.values())
        model = UNetModel(UNetParams()).fit(images, px, masks)
        a.final.parent.mkdir(parents=True, exist_ok=True)
        model.save(a.final)
        print(f"saved {a.final}", flush=True)


def collect_sets(a, ap):
    """{set name: [checkpoint paths]} in output order."""
    if a.checkpoints:
        missing = [p for p in a.checkpoints if not p.is_file()]
        if missing:
            ap.error(f"checkpoint not found: {missing[0]}")
        return {"custom": a.checkpoints}
    sets = {}
    folds = sorted(p for p in a.checkpoint_dir.glob("fold_*") if p.suffix in (".pt", ".pkl") and p.is_file())
    if "folds" in a.sets:
        if folds:
            sets.update({p.stem: [p] for p in folds})
        else:
            print(f"note: no fold checkpoints in {a.checkpoint_dir}, skipping folds (run run_cv.py first)")
    if "average" in a.sets:
        if len(folds) > 1:
            sets["average"] = folds
        else:
            print("note: fewer than 2 fold checkpoints, skipping average")
    if "final" in a.sets:
        if a.final.is_file():
            sets["final"] = [a.final]
        else:
            print(f"note: {a.final} not found, skipping final (run train_final.py first)")
    if not sets:
        ap.error("nothing to predict: no checkpoints found for the requested sets")
    return sets


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", nargs="?", default="data/TEM_nxs_files")
    ap.add_argument("--model", default="unet", choices=("unet", "classical", "autocontext"),
                    help="which CV checkpoints and output folder to use (default unet)")
    ap.add_argument("--sets", nargs="+", default=["folds", "average", "final"], choices=("folds", "average", "final"))
    ap.add_argument("--checkpoint-dir", type=Path, help="fold checkpoints (default results/checkpoints/<model>)")
    ap.add_argument("--final", type=Path, default=Path("results/models/unet_final.pt"))
    ap.add_argument("--checkpoints", nargs="+", type=Path, help="explicit checkpoint files instead of the sets")
    ap.add_argument("--out", type=Path, help="output folder (default results/predictions/<model>)")
    ap.add_argument("--images", nargs="+", type=int, help="only these image numbers (default all)")
    ap.add_argument("--no-train", action="store_true", help="never train; skip sets whose checkpoints are missing")
    a = ap.parse_args()
    a.checkpoint_dir = a.checkpoint_dir or Path("results/checkpoints") / a.model
    if a.model != "unet" and not a.checkpoints:
        a.sets = [s for s in a.sets if s != "final"]          # train_final.py makes a U-Net only
    out = a.out or Path("results/predictions") / a.model

    if not a.checkpoints and not a.no_train:
        train_missing(a)
    sets = collect_sets(a, ap)
    models = {p: load_model(p) for paths in sets.values() for p in paths}       # each file loaded once
    for name, paths in sets.items():
        print(f"{name}: {', '.join(str(p) for p in paths)}", flush=True)
        (out / name).mkdir(parents=True, exist_ok=True)

    ds = NexusImageDataset(a.data_dir)
    if not ds.images:
        ap.error(f"no original TEM NeXus files found in {a.data_dir}")

    rows = {name: [] for name in sets}
    for n, im in sorted(ds.images.items()):
        if a.images and n not in a.images:
            continue
        img, px, stem = im.image, im.pixel_width_nm, im.path.stem
        probas = {p: m.predict_proba(img, px) for p, m in models.items()}          # one run per model
        gt = ds.annotations[n].image if n in ds.annotations else None
        notes = []
        for name, paths in sets.items():
            if len(paths) == 1:
                prob, wpx, scale = probas[paths[0]]
            else:
                prob = np.mean([probas[p][0] for p in paths], axis=0)
                _, wpx, scale = probas[paths[0]]
            mask, prob = finish(prob, wpx, scale, img.shape, models[paths[0]].p)

            d = out / name
            numpy_to_png(mask, d / f"{stem}_mask.png")
            overlay(img, mask).save(d / f"{stem}_overlay.png")
            if name in NPY_SETS:
                np.save(d / f"{stem}_mask.npy", mask)
                np.save(d / f"{stem}_prob.npy", prob.astype(np.float16))

            row = {"image": f"{n:02d}", "set": name, "pixel_nm": round(px, 2), "annotated": gt is not None,
                   "mask_area_um2": round(mask.sum() * px * px / 1e6, 2),
                   "pieces": ndi.label(mask, np.ones((3, 3)))[1],
                   "mean_prob_in_mask": round(float(prob[mask].mean()), 3) if mask.any() else 0.0,
                   "f1_vs_annotation": "" if gt is None else round(centreline_f1(mask, gt, px)[0], 3),
                   "fold_agreement": ""}
            rows[name].append(row)
            notes.append(f"{name} {row['mask_area_um2']} um2" + (" EMPTY" if not mask.any() else ""))

        if "average" in sets:      # how much do the fold models agree on this image?
            fold_masks = [finish(*probas[p], img.shape, models[p].p)[0] for p in sets["average"]]
            agree = round(float(np.mean([iou(x, y) for x, y in combinations(fold_masks, 2)])), 3)
            rows["average"][-1]["fold_agreement"] = agree
            notes.append(f"fold agreement {agree}")
        print(f"{stem} ({px:.2f} nm/px): " + ", ".join(notes), flush=True)

    fields = list(next(iter(rows.values()))[0])
    for name, r in rows.items():
        with open(out / name / "summary.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(r)
    with open(out / "summary_all.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader()
        for r in rows.values():
            w.writerows(r)
    print(f"wrote {', '.join(sets)} to {out}/ (summary_all.csv compares them)")


if __name__ == "__main__":
    main()

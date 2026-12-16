"""Centre-line F1 against the distance tolerance, from the saved CV fold models (no retraining).

    uv run python scripts/tolerance_curve.py data/TEM_nxs_files                  # unet and classical, if present
    uv run python scripts/tolerance_curve.py data/TEM_nxs_files --models unet

Each annotated image is scored only by the fold model that did not train on it (fold_0k tested FOLDS[k-1]),
so the numbers are as honest as the CV. Needs results/checkpoints/<model>/fold_01..03 from
`run_cv.py` (which saves them). Writes results/tolerance_curve.csv (one row per model x image x tolerance)
and, if matplotlib is installed (`uv add matplotlib`), results/tolerance_curve.png.

Reading it: F1 that climbs steeply from 30 to 120 nm means the model finds the right membrane but a few
pixels beside the hand-drawn line (harmless for thickness and gaps). F1 that stays flat means real misses
or extra detections.
"""
import argparse
import csv
import pickle
from pathlib import Path

import numpy as np

from bmseg.evaluate import FOLDS, TOLERANCES_NM, centreline_f1, load_annotated


def load_model(checkpoint: Path):
    if checkpoint.suffix == ".pt":
        from bmseg.segment.unet import UNetModel          # imported lazily: needs torch
        return UNetModel.load(checkpoint)
    with checkpoint.open("rb") as file:
        return pickle.load(file)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", nargs="?", default="data/TEM_nxs_files")
    ap.add_argument("--models", nargs="+", default=["unet", "classical"])
    ap.add_argument("--checkpoint-root", type=Path, default=Path("results/checkpoints"))
    ap.add_argument("--tolerances", nargs="+", type=float, default=list(TOLERANCES_NM))
    ap.add_argument("--out", type=Path, default=Path("results/tolerance_curve.csv"))
    a = ap.parse_args()

    data = load_annotated(a.data_dir)
    rows, curves = [], {}
    for name in a.models:
        cks = [next(iter(sorted((a.checkpoint_root / name).glob(f"fold_{k:02d}.*"))), None)
               for k in range(1, len(FOLDS) + 1)]
        if not all(cks):
            print(f"note: {name}: fold checkpoints missing in {a.checkpoint_root / name}, skipped "
                  f"(run run_cv.py --model {name})")
            continue
        per_tol = {t: [] for t in a.tolerances}
        for ck, test in zip(cks, FOLDS):
            model = load_model(ck)
            for n in test:
                img, px, gt = data[n]
                mask, _ = model.predict(img, px)
                for t in a.tolerances:
                    f1, prec, rec = centreline_f1(mask, gt, px, t)
                    per_tol[t].append(f1)
                    rows.append({"model": name, "fold": ck.stem, "image": f"{n:02d}", "pixel_nm": round(px, 2),
                                 "tolerance_nm": t, "f1": round(f1, 4), "precision": round(prec, 4),
                                 "recall": round(rec, 4)})
        curves[name] = per_tol
        print(f"{name}: " + "  ".join(f"{t:g} nm F1 {np.mean(v):.2f}" for t, v in per_tol.items()), flush=True)

    if not rows:
        ap.error("no model had all fold checkpoints")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"wrote {a.out}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: no plot (uv add matplotlib)")
        return
    fig, ax = plt.subplots(figsize=(5, 3.5), dpi=150)
    for name, per_tol in curves.items():
        ts = list(per_tol)
        mean = [np.mean(per_tol[t]) for t in ts]
        lo = [np.min(per_tol[t]) for t in ts]
        hi = [np.max(per_tol[t]) for t in ts]
        ax.plot(ts, mean, marker="o", label=f"{name} (mean of {len(per_tol[ts[0]])} images)")
        ax.fill_between(ts, lo, hi, alpha=0.15)
    ax.axvline(60, color="grey", lw=0.8, ls="--")
    ax.text(62, 0.03, "main metric", color="grey", fontsize=7)
    ax.set_xscale("log")
    ax.set_xticks(a.tolerances, [f"{t:g}" for t in a.tolerances])
    ax.set_xlabel("tolerance (nm)")
    ax.set_ylabel("centre-line F1")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("F1 vs tolerance, 3-fold CV (band = min to max image)", fontsize=9)
    fig.tight_layout()
    png = a.out.with_suffix(".png")
    fig.savefig(png)
    print(f"wrote {png}")


if __name__ == "__main__":
    main()

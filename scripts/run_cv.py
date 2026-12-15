"""Run the 3-fold cross-validation of a segmentation model on the annotated TEM images.

    python scripts/run_cv.py data/TEM_nxs_files [--out results/cv_classical.csv]
"""
import argparse
import csv
from pathlib import Path

from bmseg.evaluate import cross_validate, load_annotated, summarise
from bmseg.segment.classical import AutoContextBaseline, BMBaseline, Params

def _unet():
    from bmseg.segment.unet import UNetModel          # imported lazily: needs torch
    return UNetModel


MODELS = {"classical": lambda: BMBaseline, "autocontext": lambda: AutoContextBaseline, "unet": _unet}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", nargs="?", default="data/TEM_nxs_files")
    ap.add_argument("--model", default="classical", choices=sorted(MODELS))
    ap.add_argument("--out", default=None, help="CSV path (default results/cv_<model>.csv)")
    ap.add_argument("--checkpoint-dir", type=Path,
                    help="Checkpoint folder (default checkpoints/<model> beside the CSV)")
    a = ap.parse_args()

    out = Path(a.out or f"results/cv_{a.model}.csv")
    checkpoint_dir = a.checkpoint_dir or out.parent / "checkpoints" / a.model
    rows = cross_validate(load_annotated(a.data_dir), Params(), model_cls=MODELS[a.model](),
                          checkpoint_dir=checkpoint_dir)
    s = summarise(rows)
    print(f"\nCV over {s['n_images']} images: centre-line F1 {s['f1_mean']:.2f} "
          f"(range {s['f1_min']:.2f}-{s['f1_max']:.2f}), precision {s['precision_mean']:.2f}, "
          f"recall {s['recall_mean']:.2f}, Dice {s['dice_mean']:.2f}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

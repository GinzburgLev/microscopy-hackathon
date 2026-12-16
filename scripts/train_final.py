"""Train the final U-Net on all annotated TEM images and save it.

    uv run python scripts/train_final.py data/TEM_nxs_files [--out results/models/unet_final.pt] [--steps 800]

The cross-validation measures how good the model is; this model is the one used for the 46 predictions.
Thresholds (hi=0.5, lo=0.3, min_len_nm=1000) are the UNetParams defaults, the values all three CV folds chose.
"""
import argparse
import time
from dataclasses import replace
from pathlib import Path

from bmseg.evaluate import load_annotated
from bmseg.segment.unet import UNetModel, UNetParams


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", nargs="?", default="data/TEM_nxs_files")
    ap.add_argument("--out", type=Path, default=Path("results/models/unet_final.pt"))
    ap.add_argument("--steps", type=int, default=UNetParams().steps, help="training steps (default 800)")
    a = ap.parse_args()

    data = load_annotated(a.data_dir)
    print("training on images", ", ".join(f"{n:02d} ({px:.2f} nm/px)" for n, (_, px, _) in data.items()), flush=True)
    images, px, masks = zip(*data.values())

    t0 = time.time()
    model = UNetModel(replace(UNetParams(), steps=a.steps)).fit(images, px, masks)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(a.out)
    print(f"saved {a.out} after {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

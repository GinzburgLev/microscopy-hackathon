"""Predict segmentation masks for all original TEM images with each saved CV model."""

import argparse
import pickle
from pathlib import Path

from bmseg.io.nexus import NexusImageDataset
from bmseg.io.utils import numpy_to_png


def load_model(checkpoint: Path):
    if checkpoint.suffix == ".pt":
        from bmseg.segment.unet import UNetModel

        return UNetModel.load(checkpoint)
    with checkpoint.open("rb") as file:
        return pickle.load(file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", nargs="?", default="data/TEM_nxs_files")
    parser.add_argument("--model", default="classical", choices=("classical", "autocontext", "unet"))
    parser.add_argument("--checkpoint-dir", type=Path,
                        help="Folder of checkpoints from a trusted run (default results/checkpoints/<model>)")
    parser.add_argument("--out", type=Path,
                        help="Output folder for PNG masks (default results/predictions/<model>)")
    args = parser.parse_args()

    checkpoint_dir = args.checkpoint_dir or Path("results/checkpoints") / args.model
    out = args.out or Path("results/predictions") / args.model
    suffix = "pt" if args.model == "unet" else "pkl"
    checkpoints = sorted(path for path in checkpoint_dir.glob(f"fold_*.{suffix}") if path.is_file())
    if not checkpoints:
        parser.error(f"no fold_*.{suffix} checkpoints found in {checkpoint_dir}")

    dataset = NexusImageDataset(args.data_dir)
    if not dataset.images:
        parser.error(f"no original TEM NeXus files found in {args.data_dir}")

    for checkpoint in checkpoints:
        model = load_model(checkpoint)
        fold_out = out / checkpoint.stem
        fold_out.mkdir(parents=True, exist_ok=True)
        for image in dataset.images.values():
            mask, _ = model.predict(image.image, image.pixel_width_nm)
            numpy_to_png(mask, fold_out / f"{image.path.stem}_mask.png")
        print(f"{checkpoint.name}: wrote {len(dataset.images)} masks to {fold_out}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3

import os
import numpy as np
from bmseg.io.nexus import NexusImageDataset

directory = "data/TEM_source_images"
os.makedirs(directory, exist_ok=True)

if __name__ == "__main__":
    dataset = NexusImageDataset("data/TEM_nxs_files")
    for i, image in dataset.images.items():
        image.save_png(f"{directory}/tem_{i:02d}.png")
    for i, image in dataset.annotations.items():
        image.save_png(f"{directory}/tem_{i:02d}_annotated.png")

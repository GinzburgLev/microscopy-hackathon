# Finding and measuring the basement membrane in lung TEM images

This repository contains our work on challenge 1.12 of the [**ML for Microscopy Hackathon 3**](https://kaliningroup.github.io/mic_hackathon_3/)
(HU Berlin, December 2026), based on electron-microscopy data kindly provided by the Charité.

Try the live demo: [🤗 kmoral/lamina](https://huggingface.co/spaces/kmoral/lamina)

## What this project is about

The basement membrane is a very thin layer, only tens of nanometres thick, that separates cells from the
tissue underneath them. In the lung's tiny air sacs it lies between the air space and the blood
vessels. Changes in its thickness, or places where it is interrupted, can tell us a lot about the
health of the tissue. Measuring this by hand on electron-microscope images takes a long time, so we
wanted to see how much of it a computer can do for us.

Our approach has three parts:

1. **Finding the membrane.** We trained a neural network (a U-Net) on the 9 images in which experts had
   drawn the membrane by hand, and then let it draw the membrane on all 46 images.
2. **Checking how well this works.** Each hand-drawn image was tested with a model that had never seen
   it. On a scale from 0 to 1, the U-Net reaches 0.66 to 0.72, compared with 0.27 for a simpler
   classical model that we used as a baseline.
3. **Measuring the membrane.** Along the whole length of the membrane, we estimate its thickness directly
   from the image brightness and look for the places where it is interrupted.

## Getting started

After installing the dependencies once, two commands are enough to reproduce the main results:

```bash
uv sync --extra dev --extra unet                                        # install (only needed once)
uv run python scripts/predict_from_checkpoints.py data/TEM_nxs_files    # find the membrane
uv run python -m bmseg.masked_image_analysis                            # measure the thickness
```

All results are written to the `results/` folder. A nice place to start looking is
`results/predictions/unet/final/`, where the `*_overlay.png` pictures show each image with the membrane
the model found outlined in red.

Our results are stored in a LFS-tracked archive: `unzip results.zip` unpacks them directly into `results/`.

## Further reading

| If you would like to... | Have a look at |
| --- | --- |
| run the pipeline and understand what each script does | [`docs/GUIDE.md`](docs/GUIDE.md) |
| look up a specific function or option | [`docs/REFERENCE.md`](docs/REFERENCE.md) |
| understand or tune the thickness measurement | [`docs/THICKNESS.md`](docs/THICKNESS.md) |

## What you will find in the repository

| Folder | Contents |
| --- | --- |
| `data/TEM_nxs_files/` | the 46 microscope images and the 9 hand-drawn examples, as NeXus files |
| `src/bmseg/` | the code for reading the files, the two models, the testing and the thickness measurement |
| `scripts/` | the commands for running the pipeline, explained in `docs/GUIDE.md` |
| `tests/` | automatic checks, which can be run with `uv run pytest -q tests` |
| `results/` | everything the scripts produce (kept out of git and shared as `results.zip`) |
| `docs/` | the guides |

## About the data

### Where the data comes from

- **Tissue:** the images show lung tissue (sample `Os80_IIb`), cut into ultrathin sections of roughly
  50 to 70 nm. In the alveoli, the basement membrane lies beneath the cells lining the air space and
  beneath the cells lining the neighbouring blood capillaries. Where the barrier between air and blood
  is thinnest, these two membranes merge into a single shared layer.
- **Microscope:** the images were taken on a Zeiss EM 906 transmission electron microscope (TEM) at the
  Charité, operated at 80 kV with a LaB6 electron source and a 2048 × 2048 CCD camera.
- **People:** the images were recorded by Sara Timm and analysed together with Matthias Ochs (Charité);
  the challenge was set up together with Christoph Koch (Humboldt-Universität zu Berlin).
- **Storage:** the data is published as NeXus files on the HU Berlin [NOMAD server](https://nomad.physik.hu-berlin.de/projects/NE1mfyAZTMGXYMzBg_bhCQ) , and a copy of about 200 MB is included in `data/TEM_nxs_files/`.

### What the images look like

There are 46 images, each 2048 × 2048 pixels in 8-bit greyscale. In 9 of them (images 05, 11, 17, 26, 28,
38, 39, 44 and 46) the basement membrane has been drawn by hand; these serve as our training and test
examples.

The images were taken at different magnifications, which means that one pixel stands for a different
distance in each image. Depending on the image, the field of view ranges from about 5 µm to 53 µm:

| Pixel size | Number of images | Field of view | Hand-drawn examples at this size |
| --- | --- | --- | --- |
| 2.55 nm | 1 | 5.2 µm | none |
| 3.38 nm | 11 | 6.9 µm | 17, 26, 44, 46 |
| 4.19 nm | 8 | 8.6 µm | none |
| 5.51 nm | 18 | 11.3 µm | 11, 28, 38, 39 |
| 7.35 nm | 1 | 15.1 µm | none |
| 12.13 nm | 2 | 24.8 µm | none |
| 15.61 nm | 2 | 32.0 µm | 05 |
| 19.98 nm | 2 | 40.9 µm | none |
| 25.73 nm | 1 | 52.7 µm | none |

For this reason, all of our code works in nanometres rather than in pixels. Since the hand-drawn examples
cover only three of these nine sizes, the results for the most zoomed-out images (12 nm per pixel and
above) are worth checking by eye.

### How the files are organised

| File | Contents |
| --- | --- |
| `Os80_IIb_NN.nxs` | the original image number NN (01 to 46) |
| `Os80_IIb_NN_Basallamina.nxs` | the same image together with the hand-drawn membrane as a black-and-white mask |
| `*.yaml` | NOMAD metadata about the sample, the microscope and the people involved; the code does not need these |

Inside each NeXus file, the image is stored under `entry1/measurement/event1/image1/image_2d/real`, and
the pixel positions in nanometres under `axis_i` and `axis_j`. In the hand-drawn files, the mask is stored
under `event2` instead. As the drawing is also visible in the `event1` image of those files, the models
always read the image itself from the original file.

The same NOMAD upload also contains 7 slices recorded with serial block-face SEM (SBF-SEM), one of them
hand-drawn. We have not used these yet, but they would be a natural next step.

## References

- NOMAD. (2026, December 7). AI-Powered Basement Membrane Segmentation and Quantification. Humboldt-Universität zu Berlin. https://nomad.physik.hu-berlin.de/projects/NE1mfyAZTMGXYMzBg_bhCQ/
- Archit, A., Freckmann, L., Nair, S. et al. Segment Anything for Microscopy. Nat Methods 22, 579–591 (2025). https://doi.org/10.1038/s41592-024-02580-4
- Schneider, J.P., Hegermann, J. & Wrede, C. Volume electron microscopy: analyzing the lung. Histochem Cell Biol 155, 241–260 (2021). https://doi.org/10.1007/s00418-020-01916-3 

## Team

We are three research software scientists from FAIRmat:

- [Ksenia Briling](https://www.linkedin.com/in/ksenia-briling-2939b2373/), PhD [@briling](https://github.com/briling)
- [Lev Ginzburg](https://www.linkedin.com/in/lev-ginzburg-b2744522a/), PhD [@GinzburgLev](https://github.com/GinzburgLev)
- [Keila Moral](https://www.linkedin.com/in/kmoralfig/), PhD [@keila-moral](https://github.com/keila-moral)

# Shape Induced Multi-class Deep Graph Cut for Hippocampus Subfield Segmentation

[![ICPR 2024](https://img.shields.io/badge/ICPR-2024-blue)](https://doi.org/10.1007/978-3-031-78201-5_16)
[![DOI](https://img.shields.io/badge/DOI-10.1007%2F978--3--031--78201--5__16-informational)](https://doi.org/10.1007/978-3-031-78201-5_16)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-green)](https://www.python.org/)
[![PyTorch 2.15](https://img.shields.io/badge/PyTorch-2.15-orange)](https://pytorch.org/)
[![MONAI 1.6](https://img.shields.io/badge/MONAI-1.6-teal)](https://monai.io/)

> **Arijit De**<sup>1</sup>, **Ananda S. Chowdhury**<sup>1</sup>
>
> <sup>1</sup>Jadavpur University, Kolkata, India
>
> *Pattern Recognition. ICPR 2024. Lecture Notes in Computer Science, vol 15313, Springer, Cham* &nbsp;·&nbsp; [Paper (Springer)](https://doi.org/10.1007/978-3-031-78201-5_16) &nbsp;·&nbsp; [PDF](paper/ICPR_2024.pdf) &nbsp;·&nbsp; [App](#try-the-app)

* * *

## Overview

**Shape induced Multi-class Deep Graph Cut (SMDGC)** segments the hippocampus in 3D MRI into three subfields,
**CA1-3**, **CA4/DG** and **Subiculum (SUB)**. It extends [Deep Graph Cut](https://github.com/arijitde92/DeepGraphCut)
(DGC, EMBC 2022) from two labels to many, and takes every term of the graph-cut energy from the voxel-wise class
probabilities of a 3D UNet:

1. **Multi-class deep graph cut**: the data term, the smoothness term and their weight λ are computed from the
   UNet probabilities of each label. The UNet segmentation also seeds the graph cut, so nothing is set by hand.
2. **Deep-learned shape term**: the UNet probability map, thresholded at κ, is the shape template. Its distance
   function is added to the smoothness term with an adaptive weight η that is also read from the probabilities.
3. **Deep-learned α-β swap**: the multi-label energy is minimised with α-β swap moves. The UNet decides the
   voxels it is confident about, and only the remaining voxels go into each min-cut. This shortens the run time.

<p align="center">
  <img src="assets/pipeline.png" width="100%" alt="SMDGC pipeline">
</p>

<sub>Drawn on case `s01_R` of the dataset. No trained weights are shipped with this repository, so the last panel
shows the manual labels.</sub>

### Energy function

$$\zeta_{SMDGC}=\sum_{x\in X,\;y\in Ne(x),\;f_x\neq f_y}\Big[B_{DGC}(f_x,f_y)+\eta\,S_{DGC}\Big]\;+\;\lambda_{DGC}(f_x)\sum_{x\in X}R_{DGC}(f_x)$$

For two neighbouring voxels $x$, $y$ that take the different labels $\alpha$ and $\beta$:

| Term | Expression |
| --- | --- |
| Data term (Eq. 9) | $R_{DGC}(f_x) = -\ln Pr(f_x{=}\alpha)_{UN}$ |
| Smoothness term (Eq. 6) | $B_{DGC}(f_x,f_y)=K_{(x,y)}\exp\left(-\frac{(I_x-I_y)^2}{2\sigma^2}\right)\frac{1}{d(x,y)}\frac{1}{\delta(x,y)_{DGC}}$ |
| Probability difference (Eq. 8) | $\delta(x,y)_{DGC}=\lvert Pr(f_x{=}\alpha)-Pr(f_y{=}\alpha)\rvert+\lvert Pr(f_x{=}\beta)-Pr(f_y{=}\beta)\rvert$ |
| Probability agreement (Eq. 7) | $K_{(x,y)} = 1-\tfrac{1}{2}\,\delta(x,y)_{DGC}$ |
| Shape weight (Eq. 12) | $\eta=\exp\left(-\tfrac{1}{2}\left[(Pr(f_x{=}\alpha)-Pr(f_y{=}\alpha))^2+(Pr(f_x{=}\beta)-Pr(f_y{=}\beta))^2\right]\right)$ |
| Shape term (Eq. 13) | $S_{DGC}=\bar\phi_{\mathcal G}\left(\frac{x+y}{2}\right)$, the unsigned distance to the boundary of $\mathcal G=\lbrace Pr>\kappa\rbrace$ |
| Weight factor | $\lambda_{DGC}(x) = P\,\psi_{UN}(x)$, with $\psi_{UN}(x)$ the gap between the two most probable labels of $x$ |
| Deep-learned swap (Eq. 11) | a voxel labelled $\alpha$ or $\beta$ takes $\alpha$ if $Pr(\alpha)-Pr(\beta)>\tau$, takes $\beta$ if $Pr(\beta)-Pr(\alpha)>\tau$, and is decided by the min-cut otherwise |

With two labels and $Pr(\beta)=1-Pr(\alpha)$ these are exactly the expressions of the binary Deep Graph Cut.

* * *

## Results

Dice score of SMDGC on the Kulaga-Yoskovitz dataset, 5-fold cross validation, mean ± standard deviation.

| CA1-3 | CA4/DG | SUB | Mean |
| --- | --- | --- | --- |
| 0.933 ± 0.007 | 0.9078 ± 0.013 | 0.903 ± 0.008 | 0.9146 ± 0.009 |

<p align="center"><img src="results/fig_s09.png" width="100%" alt="SMDGC segmentation of subject s09"></p>

<sub>Subject s09, both hippocampi, sagittal slice. Red: CA1-3, blue: CA4/DG, green: SUB. The last column marks
the voxels where SMDGC and the manual labels disagree.</sub>

<p align="center"><img src="assets/training_curves_5fold.png" width="100%" alt="Training loss and validation Dice over the five folds"></p>

<sub>Training over the five folds (100 epochs): (a) training loss, (b) SMDGC validation Dice of each subfield
(mean ± 1 SD across folds).</sub>

* * *

## Try the App

A standalone application lets you upload your own scan and test the model, with no Python or installation.

**[Download the SMDGC app](https://drive.google.com/file/d/129re-vPsOF2RD4HvzRpgwj45O8VWGwMV/view?usp=sharing)**

Unzip the download and run the `.exe` file.

* * *

## Repository Structure

```text
SMDGC/
├── smdgc/                       # importable package
│   ├── config.py                # all paths and hyperparameters
│   ├── data.py                  # cropping, cross-validation folds, MONAI transforms
│   ├── model.py                 # multi-class 3D residual UNet
│   ├── metrics.py               # Dice of the three subfields
│   └── graphcut/                # shape induced multi-class deep graph cut
│       ├── energy.py            # data term, λ, smoothness term, cost of a cut, total energy
│       ├── shape.py             # shape template, distance function S_DGC
│       ├── swap.py              # standard and deep-learned α-β swap moves (PyMaxflow)
│       └── segment.py           # smdgc_segment(): Algorithm 1
├── scripts/
│   ├── prepare_data.py          # MNI-HISUB25 -> hippocampus crops + 5 subject-level folds
│   ├── train.py                 # train the 3D UNet, one model per fold (resumable)
│   ├── eval.py                  # held-out inference, exports probability maps
│   ├── graphcut.py              # SMDGC and its ablation variants, with timing
│   ├── compute_metrics.py       # per-case + summary Dice tables
│   └── make_figures.py          # figures used in this README
├── tests/                       # pytest suite (energy, shape term, swap moves, data, metrics)
├── checkpoints/fold<k>/         # best_model.pth, last.pth (created by train.py)
├── results/                     # metrics_per_case.csv, summary.json, results.md, fold<k>/log_fold<k>.csv
├── assets/                      # figures
├── paper/ICPR_2024.pdf
└── requirements.txt
```

* * *

## Installation

### Requirements

- Python 3.10 or newer (tested with 3.12)
- An NVIDIA GPU with at least 8 GB of memory for training (inference also runs on the CPU)
- No C++ compiler is needed: the graph cut runs on [PyMaxflow](https://github.com/pmneila/PyMaxflow) wheels.
  It runs on the CPU and needs up to about 5 GB of RAM for the standard-swap ablation.

### Step 1: Clone

```bash
git clone https://github.com/arijitde92/SMDGC
cd SMDGC
```

### Step 2: Virtual environment

```bash
# with uv (recommended)
uv venv .venv --python 3.12
# or with the standard library
python -m venv .venv

# activate
source .venv/bin/activate          # Linux / macOS
.venv\Scripts\activate             # Windows CMD / PowerShell
source .venv/Scripts/activate      # Windows Git Bash
```

### Step 3: PyTorch (pick your CUDA version)

```bash
pip install torch                                                      # Linux: the default build includes CUDA
# pip install torch --index-url https://download.pytorch.org/whl/cu128 # Windows, or a specific CUDA version
# pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU only
```

### Step 4: Remaining dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Verify

```bash
python -c "import torch, monai, maxflow; print(torch.__version__, torch.cuda.is_available(), monai.__version__, maxflow.__version__)"
python -m pytest tests
```

* * *

## Dataset

We use the **Kulaga-Yoskovitz dataset** ([MNI-HISUB25 on NITRC](https://www.nitrc.org/projects/mni-hisub25)):
25 healthy adults with submillimetric T1 and T2 images and manual labels of three hippocampal subfields in
both hemispheres. The release already contains all volumes in MNI152 space at 0.4 mm isotropic resolution.

Extract the download as follows (or pass its location with `--raw-dir`):

```text
data/raw/mni-hisub25/mri_dataset/
├── s01/
│   ├── s01_t1w_hires_defaced_MNI.nii.gz
│   ├── s01_t2w_hires_defaced_MNI.nii.gz
│   ├── s01_hippolabels_hres_L_MNI.nii.gz
│   └── s01_hippolabels_hres_R_MNI.nii.gz
├── s02/ ...
└── s25/
```

Then crop the hippocampi and create the folds:

```bash
python scripts/prepare_data.py          # --raw-dir /path/to/mri_dataset if the data is elsewhere
```

```text
data/
├── processed/{t1,t2,label}/<subject>_<L|R>.nii.gz   # 50 crops of 112 × 144 × 128 voxels
└── splits/folds.csv                                 # case, subject, side, fold
```

Following Manjón *et al.* (2022), every hippocampus is cropped to a fixed box in MNI space and the left crops
are mirrored, which gives 2 × 25 = 50 samples in one orientation. The five folds are formed over subjects, so
both hemispheres of a subject are always in the same fold.

| Label value | Subfield |
| --- | --- |
| 0 | Background |
| 1 | CA1-3 |
| 2 | Subiculum (SUB) |
| 3 | CA4/DG |

* * *

## Usage

### Step 1: Train the 3D UNet

```bash
python scripts/train.py --fold 0        # one fold
python scripts/train.py --fold all      # the five folds, one after the other
# continue an interrupted run
python scripts/train.py --fold 0 --resume
```

For fold *k*, the 10 crops of the 5 subjects in the fold are the test set, 4 crops (2 subjects) are held out
for validation and the other 36 are used for training. `checkpoints/fold<k>/best_model.pth` keeps the weights
with the best validation Dice, `checkpoints/fold<k>/last.pth` the full training state for `--resume`.
TensorBoard logs are written to `results/logs`, the per-epoch history (training loss and the
validation Dice of each subfield) to `results/fold<k>/log_fold<k>.csv`.

### Step 2: Export the UNet probability maps of the held-out cases

```bash
python scripts/eval.py                  # -> results/unet_outputs/<case>_{prob,pred}.nii.gz, index.csv
```

### Step 3: Shape induced multi-class deep graph cut

```bash
python scripts/graphcut.py                        # SMDGC -> results/smdgc_outputs/<case>.nii.gz, timing.csv
# ablations of Table 2
python scripts/graphcut.py --variant dgc-dlswap   # no shape term, deep-learned α-β swap
python scripts/graphcut.py --variant dgc-swap     # no shape term, standard α-β swap
```

The same function can be called on any probability map:

```python
from smdgc.graphcut import smdgc_segment
labels = smdgc_segment(image, prob)     # image: (X, Y, Z), prob: (classes, X, Y, Z) softmax, class 0 = background
```

### Step 4: Metrics and figures

```bash
python scripts/compute_metrics.py       # -> results/metrics_per_case.csv, summary.json, results.md
python scripts/make_figures.py          # -> assets/*.png
```

* * *

## Hyperparameters

All values are defined in [`smdgc/config.py`](smdgc/config.py).

| Parameter | Value |
| --- | --- |
| Input modality | T2 (1 channel); `MODALITIES` also accepts `"t1"` or both |
| Input size | 112 × 144 × 128 crop at 0.4 mm (no resampling) |
| Intensity normalisation | zero mean, unit standard deviation per volume |
| Augmentation | left/right mirroring of the left hippocampus (done once, in `prepare_data.py`) |
| Network | MONAI 3D UNet, channels (16, 32, 64, 128, 256), strides 2, 2 residual units, 4.81 M parameters, 4 output classes |
| Loss | Dice loss (softmax) |
| Optimiser | Adam, lr 1e-4, weight decay 1e-5 |
| Batch size | 2 |
| Epochs | 100 |
| Cross validation | 5 folds over subjects, seed 42 |
| Graph cut seeds | UNet segmentation (argmax of the probabilities) |
| κ (shape template threshold) | 0.5 |
| τ (confidence threshold of the deep-learned swap) | 0.5 |
| σ (smoothness term) | standard deviation of the image intensities |
| λ | P · ψ(x) per voxel, P = 1 |
| Neighbourhood | 26-connected 3D grid |
| Intensity image of the graph cut | T2 crop |
| Graph cut run time | ≈ 3 s / volume with the deep-learned swap, ≈ 16 s with the standard swap (CPU, PyMaxflow; measured on simulated probability maps, a trained UNet will give other numbers) |

* * *

## Tested Environment

| Package | Version |
| --- | --- |
| OS | Ubuntu 24.04 |
| GPU | NVIDIA GeForce RTX 3060 (12 GB) |
| Python | 3.12 |
| PyTorch | 2.15.0 + CUDA 13.2 |
| MONAI | 1.6.2 |
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| nibabel | 5.5.0 |
| PyMaxflow | 1.3.2 |

Run in this environment: the test suite, data preparation, training of the 3D UNet for 100 epochs on each of
the five folds, and the graph cut on full-size crops.

* * *

## Citation

De, A., Chowdhury, A.S. (2025). Shape Induced Multi-class Deep Graph Cut for Hippocampus Subfield Segmentation.
In: Antonacopoulos, A., Chaudhuri, S., Chellappa, R., Liu, CL., Bhattacharya, S., Pal, U. (eds) Pattern
Recognition. ICPR 2024. Lecture Notes in Computer Science, vol 15313. Springer, Cham.
https://doi.org/10.1007/978-3-031-78201-5_16

```bibtex
@inproceedings{de2025smdgc,
  title     = {Shape Induced Multi-class Deep Graph Cut for Hippocampus Subfield Segmentation},
  author    = {De, Arijit and Chowdhury, Ananda S.},
  editor    = {Antonacopoulos, A. and Chaudhuri, S. and Chellappa, R. and Liu, C.-L. and Bhattacharya, S. and Pal, U.},
  booktitle = {Pattern Recognition. ICPR 2024},
  series    = {Lecture Notes in Computer Science},
  volume    = {15313},
  year      = {2025},
  publisher = {Springer, Cham},
  doi       = {10.1007/978-3-031-78201-5_16}
}
```

## Acknowledgements

Arijit De was supported by the Tata Consultancy Services Research Scholar Program (TCS-RSP). This work builds
on [Deep Graph Cut](https://github.com/arijitde92/DeepGraphCut). The min-cuts are solved with
[PyMaxflow](https://github.com/pmneila/PyMaxflow) and the UNet uses [MONAI](https://monai.io/).
Dataset: Kulaga-Yoskovitz *et al.*, Scientific Data 2015. Preprocessing: Manjón *et al.*, Scientific Reports 2022.

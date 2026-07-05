## ARU-Net and U-Net Architectures for Brain MRI Segmentation

A collection of Jupyter notebooks implementing U-Net variants — **2D U-Net**, **3D U-Net**, and **ARU-Net** (Attention Residual U-Net) — for brain-tumor segmentation on the BraTS 2018/2019/2020 MRI datasets.

The notebooks span two deep-learning frameworks:

- **PyTorch** — the 2D and 3D U-Net baselines (`UNET.ipynb`, `3D-UNET.ipynb`).
- **TensorFlow / Keras** — the ARU-Net experiments (`aru-net-brats2018.ipynb`, `aru-net-brats2019.ipynb`, `aru_net_brats2020.ipynb`).

All notebooks read NIfTI volumes with `nibabel` and were developed to run on Kaggle (the default dataset paths point at Kaggle's BraTS mounts).

---

### Repository contents

| File | Framework | Model | Data | Notes |
| --- | --- | --- | --- | --- |
| `UNET.ipynb` | PyTorch | 2D U-Net | BraTS slices | `DoubleConv`/`Down`/`Up` blocks, 4 modalities → 4 classes, trained on 128×128 slices. Includes a Dice metric, a training loop, mask visualization, and a `torchinfo` summary. |
| `3D-UNET.ipynb` | PyTorch | `LightweightUNet3D` | BraTS 2020 | Patch-based volumetric segmentation (64³ patches) with z-score normalization, Dice loss, `ReduceLROnPlateau`, and a full train/validate pipeline that saves `training_results.png`. |
| `aru-net-brats2018.ipynb` | TF/Keras | ARU-Net | BraTS 2018 | Attention + residual 2D U-Net on the mid-axial slice. |
| `aru-net-brats2019.ipynb` | TF/Keras | ARU-Net | BraTS 2019 | Same architecture as 2018, retargeted to the BraTS 2019 mount. |
| `aru_net_brats2020.ipynb` | TF/Keras | ARU-Net | BraTS 2020 | Same architecture; caps preprocessing at ~320 patients for faster iteration. |
| `Aru-net Architecture.pdf` | — | — | — | Reference slides/paper describing the ARU-Net design. |

The three ARU-Net notebooks share the same model and pipeline and differ almost entirely in the dataset path they load.

### Architecture summary

- **2D U-Net** (`UNET.ipynb`): classic encoder–decoder with double 3×3 conv blocks, max-pool downsampling, bilinear upsampling, and skip connections. 4 input modalities (FLAIR, T1, T2, T1ce) → 4-class output (background, NCR/NET, ED, ET). Trained with `CrossEntropyLoss` + Adam and a Dice-score metric.
- **3D U-Net** (`3D-UNET.ipynb`): a memory-efficient volumetric U-Net trained on random foreground patches, using Dice loss and z-score intensity normalization.
- **ARU-Net** (`aru-net-*`): a 2D U-Net augmented with **residual blocks** (`ImprovedResidualBlock`) and **attention gates** (`AttentionGate`) on the skip connections. Preprocessing applies percentile-based brain masking, morphological filtering (white/black top-hat, closing), and robust normalization. Trained with a combined Dice + cross-entropy loss and evaluated with Dice, IoU, precision/recall, and Hausdorff distance.

### What you can do with this project

- Train 2D/3D U-Net or ARU-Net models on BraTS datasets.
- Preprocess and normalize NIfTI MRI volumes.
- Evaluate segmentation quality (Dice, IoU, Hausdorff, precision/recall).
- Visualize predicted tumor masks against ground truth.

---

## Setup

Use either Conda or pip. Python 3.9–3.11 is recommended. Because the notebooks span both PyTorch and TensorFlow, keeping **separate environments** (one per framework) is the cleanest approach.

### Option A: Conda (recommended)
```bash
conda create -n unet python=3.10 -y
conda activate unet
# Core scientific stack
pip install numpy scipy scikit-image scikit-learn matplotlib seaborn tqdm opencv-python
# Medical imaging I/O
pip install nibabel
# Jupyter
pip install jupyter jupyterlab ipywidgets
# PyTorch notebooks (UNET.ipynb, 3D-UNET.ipynb)
pip install torch torchvision torchaudio torchinfo --index-url https://download.pytorch.org/whl/cpu
# TensorFlow notebooks (aru-net-*)
pip install tensorflow
```

Notes:
- For NVIDIA GPUs, install the CUDA-enabled PyTorch build from the official selector instead of the CPU `--index-url` above.
- On Apple Silicon, PyTorch's `mps` backend is available in stable PyTorch; for TensorFlow use `tensorflow-macos` + `tensorflow-metal`.

### Option B: pip (virtualenv)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install numpy scipy scikit-image scikit-learn matplotlib seaborn tqdm opencv-python nibabel jupyter jupyterlab ipywidgets torchinfo
# Pick one or install both depending on which notebooks you run
pip install torch torchvision torchaudio
pip install tensorflow
```

---

## Datasets

The notebooks target the BraTS training data:
- BraTS 2018 (`MICCAI_BraTS_2018_Data_Training`)
- BraTS 2019 (`MICCAI_BraTS_2019_Data_Training`)
- BraTS 2020 (`MICCAI_BraTS2020_TrainingData`)

Each case provides four MRI modalities (FLAIR, T1, T1ce, T2) and a segmentation label volume in NIfTI format.

The default paths in the notebooks point at Kaggle mounts (e.g. `/kaggle/input/...`). If you run locally, update the `dataset_path` / `data_path` variable in the first cell of each notebook to point at your copy.

---

## Running the notebooks

1) Start Jupyter:
```bash
jupyter lab   # or: jupyter notebook
```

2) Open a notebook:
- `UNET.ipynb` — 2D baseline; fastest to iterate, lowest VRAM.
- `3D-UNET.ipynb` — full volumetric model; needs the most GPU memory.
- `aru-net-brats2018.ipynb` / `aru-net-brats2019.ipynb` / `aru_net_brats2020.ipynb` — ARU-Net for the corresponding BraTS release.

3) Configure paths and parameters in the first cell:
- Set the dataset directory (`dataset_path` / `data_path`).
- Adjust training parameters. Defaults are roughly: 2D U-Net — 50 epochs, batch 4, lr 1e-3; 3D U-Net — 75 epochs, batch 2, lr 1e-4, 64³ patches; ARU-Net — 100 epochs, lr 1e-3.
- Device selection: PyTorch notebooks pick `cuda`/`mps`/`cpu` automatically; TensorFlow uses a GPU automatically if available.

4) Run all cells to preprocess, train, validate, and save predictions/plots.

---

## Tips and troubleshooting

- **Out-of-memory on 3D U-Net:** reduce `patch_size`, `batch_size`, or `max_patches_per_case` in the `Config` class.
- **Mixed frameworks:** keep separate environments for PyTorch and TensorFlow to avoid CUDA/cuDNN conflicts.
- **Apple Silicon:** enable `mps` in PyTorch; use `tensorflow-macos`/`tensorflow-metal` for TensorFlow acceleration.
- **Local paths:** the notebooks assume Kaggle-style directory layouts — double-check `dataset_path` before running.

---

## Citations and references

- **U-Net:** Ronneberger O., Fischer P., Brox T. "U-Net: Convolutional Networks for Biomedical Image Segmentation." MICCAI 2015.
- **3D U-Net:** Çiçek Ö. et al. "3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation." MICCAI 2016.
- **Attention U-Net:** Oktay O. et al. "Attention U-Net: Learning Where to Look for the Pancreas." 2018.
- **ARU-Net:** see `Aru-net Architecture.pdf` in this repository for the architecture and ablation details.
- **BraTS:** Menze et al., Bakas et al. Brain Tumor Segmentation (BraTS) Challenges, 2012–2020.

If you use this repository in academic work, please cite the appropriate papers above.

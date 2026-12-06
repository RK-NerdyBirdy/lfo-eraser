# LFO-Eraser: Leakage-Free Offset Audit & Reproduction Workspace

Research and reproduction workspace extending **Inference-Time Rule Eraser** (*Zhang, Lu & Sang, IEEE TMM 2026*) with the **Leakage-Free Offset (`LFO-Eraser`)** audit.

## Base Paper Citation

> Yi Zhang, Dongyuan Lu, and Jitao Sang, "Inference-Time Rule Eraser: Fair Recognition via Distilling and Removing Biased Rules," *IEEE Transactions on Multimedia*, vol. 28, pp. 4270–4285, 2026, doi: `10.1109/TMM.2026.3654438`.

```bibtex
@article{zhang2026eraser,
  author  = {Zhang, Yi and Lu, Dongyuan and Sang, Jitao},
  title   = {Inference-Time Rule Eraser: Fair Recognition via Distilling and Removing Biased Rules},
  journal = {IEEE Transactions on Multimedia},
  volume  = {28},
  pages   = {4270--4285},
  year    = {2026},
  doi     = {10.1109/TMM.2026.3654438}
}
```

## Directory Layout

```text
lfo-eraser/
├── .gitignore
├── README.md
├── requirements.txt
├── configs/
│   └── defaults.yaml             # Declared defaults (alpha, seeds, splits, datasets, models, LFO)
├── data/
│   ├── DATA_MANIFEST.md          # Generated data audit report (hashes, counts, 4-cell (Y, B) tables)
│   ├── raw/
│   │   ├── compas/               # ProPublica COMPAS raw CSV
│   │   ├── lsac/                 # LSAC bar passage CSV
│   │   ├── adult/                # Adult Census CSV (sex & race multi-bias extension)
│   │   ├── celeba/               # CelebA images + attr/partition files
│   │   ├── utkface/              # UTKFace aligned & cropped images + malformed_files.log
│   │   └── urbancars/            # UrbanCars setup instructions / generated data
│   ├── processed/                # Deterministic split indices and preprocessed artifacts
│   └── cache/                    # Cached frozen deployed-model probabilities/logits
├── docs/
│   ├── LFO-Eraser Reproduction and Modification Blueprint.md
│   └── Inference-Time_Rule_Eraser_Fair_Recognition_via_Distilling_and_Removing_Biased_Rules.pdf
├── external/
│   └── Whac-A-Mole/              # Cloned facebookresearch/Whac-A-Mole repo
├── notebooks/
├── results/
│   ├── tables/
│   ├── figures/
│   └── logs/
├── scripts/
│   ├── download_datasets.py      # Dataset acquisition & verification CLI
│   └── audit_datasets.py         # Generates data/DATA_MANIFEST.md
├── src/
│   ├── __init__.py
│   ├── data/__init__.py
│   ├── preprocessing/__init__.py
│   ├── models/__init__.py
│   ├── evaluation/__init__.py
│   └── stats/__init__.py
└── tests/
```

## Environment Setup & Reproduction Commands (Windows CPU / `uv`)

This workspace uses an isolated Python 3.12 virtual environment managed with `uv` (separate from any parent directory `.venv`). Setup auto-detects NVIDIA/CUDA GPUs (`nvidia-smi` / `CUDA_PATH`); on Windows hosts without an NVIDIA CUDA GPU, PyTorch is installed from the CPU wheel index (`https://download.pytorch.org/whl/cpu`) and `--extra-index-url https://download.pytorch.org/whl/cpu` is prepended to `requirements.txt`. If a CUDA GPU is available, remove the `+cpu` suffixes and `--extra-index-url` line or install the matching CUDA PyTorch build before pinning `requirements.txt`.

> **Important `uv` vs. `pip` note for `requirements.txt`:** When reproducing the CPU-pinned environment with `uv`, you **must** pass `--index-strategy unsafe-best-match` because shared dependencies such as `certifi` exist on both PyPI and `https://download.pytorch.org/whl/cpu` at different versions (`uv` otherwise restricts resolution to the first index containing the package). Standard `pip` searches all indexes natively and does not need that flag.

```powershell
# 1. Enter workspace
cd c:\robomaneet\projects\ML_Project\lfo-eraser

# 2. Create isolated Python 3.12 virtual environment (Astral managed Python)
uv venv .venv --python 3.12 --managed-python
.\.venv\Scripts\Activate.ps1

# 3. Install pinned dependencies
# Option A (uv):
uv pip install --no-cache --index-strategy unsafe-best-match -r requirements.txt
# Option B (pip, if --seed or pip is installed):
# pip install --no-cache-dir -r requirements.txt

# 4. Download & verify datasets
python scripts\download_datasets.py --tabular
python scripts\download_datasets.py --vision
# Optional (requires >46 GB for MS-COCO/Places generation; see data/raw/urbancars/SETUP_INSTRUCTIONS.md):
# python scripts\download_datasets.py --urbancars

# 5. Generate data audit manifest (data/DATA_MANIFEST.md)
python scripts\audit_datasets.py
```

## Dataset Provenance

| Dataset | Modality | Target `Y` | Bias `B` | Primary Source / Mirror | Expected Size & Scope Notes |
|---|---|---|---|---|---|
| **COMPAS** | Tabular | `two_year_recid` | `race` | [ProPublica GitHub](https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv) (Angwin et al. [47]) | ProPublica/AIF360 filter yields **6,172** rows total; primary arm **5,278** (`African-American` 3,175 vs. `Caucasian` 2,103). |
| **LSAC** | Tabular | `pass_bar` | `race` (`White` vs. `Non-White`) | [`tailequy/fairness_dataset`](https://github.com/tailequy/fairness_dataset) (`law_school_clean.csv`); fallback [`damtharvey/law-school-dataset`](https://github.com/damtharvey/law-school-dataset) / HF (Wightman [46]) | **~20,798** rows (`~17,491` White, `~3,307` Non-White). Leaky prediction columns (e.g., `dnn_bar_pass_prediction`) excluded. Note: base paper text says "law school admission prediction" while citing Wightman's bar passage study. |
| **Adult Census** | Tabular | `class` (`>50K`) | `sex`, `race` | OpenML `adult` v2 (ID `1590`) via `sklearn.datasets.fetch_openml` / UCI mirror | **Project extension (not in Zhang et al. 2026 or Blueprint):** added for multi-bias tabular evaluation with both `sex` and `race` preserved. |
| **CelebA** | Vision | `Blond_Hair`, `Big_Nose`, `Attractive` | `Male` | Kaggle (`jessicali9530/celeba-dataset`) or public HF mirror (`Yuehao/celeba`); Liu et al. [42] | **202,599** images (`162,770` train / `19,867` val / `19,962` test). Raw `{-1, 1}` labels mapped to `{0, 1}`. |
| **UTKFace** | Vision | `gender` | `race` (`White` vs. `Non-White`) | Kaggle (`jangedoo/utkface-new`) or public HF mirror (`py97/UTKFace-Cropped`, `nu-delta/utkface`); Zhang et al. [43] | **~20,000–23,708** valid aligned & cropped images parsed via `[age]_[gender]_[race]_[datetime].jpg` (supports `.jpg.chip.jpg`, malformed filenames logged). Constructed with `0.9` bias alignment after balanced test (`20%` smallest cell) & `10%` val holdouts. |
| **UrbanCars** | Vision | `car_type` (`urban`/`country`) | `bg`, `co_obj` | [`facebookresearch/Whac-A-Mole`](https://github.com/facebookresearch/Whac-A-Mole) in `external/Whac-A-Mole/`; Li et al. [45] | Multi-bias benchmark (`0.95` BG & Co-obj correlations, balanced val/test). Generation gated behind `--urbancars` with setup notes in `data/raw/urbancars/SETUP_INSTRUCTIONS.md`. |

**Intentional Omissions vs. Base Paper:** `C-MNIST` and `ImageNet-B` from Zhang et al. (2026) are omitted from `lfo-eraser/data/raw/` by project scope (see `docs/LFO-Eraser Reproduction and Modification Blueprint.md` §1C: `ImageNet-B` lacks class lists, severity, and counts in the paper, and `C-MNIST` at `0.995` correlation leaves ~57% of conflicting `(digit, color)` cells empty at `|D_S| = 10,000`).

## Declared Blueprint Assumptions

The published IEEE TMM 2026 paper fixes equations, splits (`5/6` `D_L` vs. `1/6` `D_S`), backbones (`ResNet-34`, `ResNet-18`), patch epochs (`100`), and metrics, but omits optimizers, learning rates, batch sizes, tabular architectures, preprocessing filters, and probability smoothing constants. All declared project assumptions live in `configs/defaults.yaml` and `docs/LFO-Eraser Reproduction and Modification Blueprint.md`, including:

- **Probability smoothing (`alpha`):** `1e-12` for `float64` (log-softmax, scikit-learn LR/MLP), `1e-7` for `float32` / XGBoost, and `0.5 / T` (`0.001` for `T = 500`) for Random Forest; sensitivity reported over `{1e-12, 1e-7, 1e-4, 1e-2}`.
- **Splits & seeds:** Vision uses seeds `[0, 1, 2]` with official splits where available and `5/6` `D_L` / `1/6` `D_S` stratified on `(Y, B)` (`20%`-smallest-cell balanced test + `10%` val + `0.9`-aligned pool for UTKFace; `1/6` train + secondary half-val arm for UrbanCars). Tabular uses 10-fold outer CV stratified on `(Y, B)` (`outer_cv_seed: 42`), `5/6` `D_L` / `1/6` `D_S` inside each 9-fold training block, and 5-fold inner CV.
- **Model & optimization defaults:** Vision `M` = `ResNet-34` (ImageNet-1k V1, 224 px, SGD `lr=1e-3`, `momentum=0.9`, `weight_decay=1e-4`, `batch_size=128`, `20` epochs, val-accuracy checkpoint; CelebA center crop `178` → resize `224`). Vision `G`/`q` = `ResNet-18` (Adam `lr=1e-4`, `weight_decay=1e-4`, `batch_size=128`, `epochs=100`, final weights). Tabular primary `M` = MLP `[64, 32]` (dropout `0.2`, Adam `lr=1e-3`, patience `10`) plus LR/RF/XGBoost grids; tabular `G`/`q` = 1-hidden-layer `32`-unit MLP (Adam `lr=1e-3`, `100` epochs).
- **Leakage & preprocessing boundaries:** `race` is excluded from default tabular features `X` (with a race-included sensitivity arm); imputers, encoders, scalers, feature selectors, and `1.5` IQR outlier caps are fitted strictly on `D_L` (for `M`) or `D_S` training folds (for `q`/`G`).
- **Base-paper errata tracked in Blueprint:** Eq. 16's `1/k` factor applies across all `k` terms; Eq. 17 full cell means are primary over Algorithm 1 single `J(x)`; Fig. 9's `alpha` label contradiction is resolved by defining `alpha` as the bias-aligned fraction; and four inconsistent reported rows (Tables II/IV/V/IX where worst-group accuracy exceeds `avg - EO/2`) are documented rather than tuned against.

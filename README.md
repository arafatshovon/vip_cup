# IEEE VIP Cup 2023: Ophthalmic Biomarker Detection

This repository contains the team's OCT biomarker experiments from the 2023 IEEE Signal Processing Society Video and Image Processing Cup. The challenge asks for six binary biomarker predictions for each OCT scan. This project uses the OLIVES challenge data and keeps the original Kaggle notebooks alongside reproducible Python scripts.

The primary experiment is a grayscale ResNet-50 trained with `BCEWithLogitsLoss`. The secondary experiment trains a supervised momentum-contrast (MoCo) encoder using clinical labels and exports scan embeddings. These scripts are research tools and are not intended for clinical decisions.

## Repository map

```text
.
├── notebooks/             # Original exploratory, training, and inference notebooks
├── scripts/               # Bash entry points
├── src/vip_cup/           # Data, models, training, inference, EDA, and MoCo code
├── outputs/               # Generated artifacts (ignored by Git)
├── pyproject.toml          # Python package and dependencies
└── README.md
```

## Dataset

The notebooks refer to the Kaggle dataset named `olives-vip-cup-2023`. Download the challenge files from the [IEEE VIP Cup 2023 materials](https://signalprocessingsociety.org/community-involvement/vip-cup-2023-icip-2023), the [official challenge document](https://signalprocessingsociety.org/sites/default/files/uploads/community_involvement/docs/vip_cup_icip_2023.pdf), or the [OLIVES starter repository](https://github.com/olivesgatech/VIPCUP2023_OLIVES). The notebook's exact Kaggle URL was not included in the project files.

Example grayscale OCT scans from the dataset:

| Sample scan 15 | Sample scan 25 |
|:---:|:---:|
| ![Grayscale OCT scan sample 15](15.png) | ![Grayscale OCT scan sample 25](25.png) |

Pass the directory that contains `TRAIN/` and `TEST/` as `--data-root`. The expected layout is:

```text
<data-root>/
├── TRAIN/
│   ├── Training_Biomarker_Data.csv
│   ├── Training_Unlabeled_Clinical_Data.xlsx
│   └── OLIVES/
│       ├── Prime_FULL/...
│       └── TREX_DME/TREX DME/...
└── TEST/
    ├── test_set_submission_template.csv
    └── RECOVERY/...
```

The path resolver also accepts the flattened `data/` layout used in the EDA notebook and a custom template path at inference time. The dataset itself is not included in this repository; access and use it under its source terms.

## Setup

Python 3.10 or later is required. Install PyTorch and the project dependencies in a virtual environment. For CUDA, install the PyTorch build that matches your system from the [official PyTorch installation selector](https://pytorch.org/get-started/locally/), then install this project:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

The scripts choose CUDA automatically when it is available. Use `--device cpu` or `--device cuda:0` to override that choice.

## EDA

Generate the label counts, dataset summary, prevalence plot, and a sample OCT montage:

```bash
bash scripts/run_eda.sh --data-root /path/to/olives-vip-cup-2023
```

Artifacts are written to `outputs/eda/`. Use `--sample-images 0` to skip the montage.

## Train and validate the main model

The default workflow runs eight folds. All scans associated with the same eye stay in one fold, and biomarker label prevalence is balanced at the eye level. For each fold, the script saves the best checkpoint, epoch history, and best validation metrics. Macro F1, averaged across the six biomarkers, is the primary score; per-biomarker F1, balanced accuracy, sensitivity, and specificity are also reported.

```bash
bash scripts/run_cv.sh \
  --data-root /path/to/olives-vip-cup-2023 \
  --output-dir outputs/cv \
  --epochs 25 \
  --batch-size 64
```

Defaults follow the notebooks where practical: 224 x 224 grayscale inputs, normalization mean `0.1706` and standard deviation `0.2112`, horizontal-flip and blur augmentation, Adam at learning rate `0.001`, and threshold `0.5`. Training starts from random initialization. If you have a compatible one-channel ResNet-50 checkpoint, provide it with `--checkpoint /path/to/checkpoint.pt`.

## Create a submission

Choose a fold checkpoint (for example, fold 1) and run inference:

```bash
bash scripts/run_inference.sh \
  --data-root /path/to/olives-vip-cup-2023 \
  --checkpoint outputs/cv/fold_01/best_model.pt \
  --output outputs/submission.csv
```

The output preserves the template's rows and columns and fills `B1` through `B6` with binary predictions. The threshold can be changed with `--threshold 0.5`. To use another template, add `--template /path/to/test_set_submission_template.csv`.

## Supervised MoCo experiment

The MoCo script joins the biomarker and clinical tables, encodes `BCVA`, `CST`, and `Eye_ID` as categorical supervision labels, trains the momentum-contrast encoder, and exports 2048-dimensional backbone features alongside the biomarker labels.

```bash
bash scripts/run_moco.sh \
  --data-root /path/to/olives-vip-cup-2023 \
  --output-dir outputs/moco \
  --epochs 20
```

Outputs include `sup_moco.pt`, `history.csv`, `config.json`, and `sup_moco_features.csv`. This experiment needs the clinical workbook. If the workbook uses different clinical column names, the script reports the available columns so the alias mapping can be updated.

## Reproducibility and notes

- The cross-validation seed defaults to `3000`; pass `--seed` to change it.
- Each fold writes its best checkpoint to `outputs/cv/fold_XX/best_model.pt` and the aggregate summary to `outputs/cv/cross_validation_summary.json`.
- Data files, checkpoints, and generated run outputs are excluded by `.gitignore`.
- Original notebooks are retained as historical research records; the scripts are the maintained command-line workflows.
- The official challenge describes six simultaneous presence/absence labels and macro-averaged F1 evaluation. See the [challenge task and evaluation](https://signalprocessingsociety.org/sites/default/files/uploads/community_involvement/docs/vip_cup_icip_2023.pdf#page=1).

## Citation

For the source data and challenge, cite the OLIVES dataset paper and the challenge materials:

> M. Prabhushankar, K. Kokilepersaud, Y. Logan, S. Trejo Corona, G. AlRegib, and C. Wykoff, “OLIVES Dataset: Ophthalmic Labels for Investigating Visual Eye Semantics,” *Advances in Neural Information Processing Systems*, 2022.

> 2023 IEEE SPS Video and Image Processing Cup, “Ophthalmic Biomarker Detection,” [official challenge document](https://signalprocessingsociety.org/sites/default/files/uploads/community_involvement/docs/vip_cup_icip_2023.pdf).

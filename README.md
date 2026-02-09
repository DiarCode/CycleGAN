# CycleGAN Pre-trained Demonstration (uv)

This project runs a full **CycleGAN horse2zebra** demo using official pre-trained weights, without training from scratch.

## What it does
- Downloads the official `horse2zebra` dataset and pre-trained model.
- Runs CycleGAN inference on test horse images.
- Computes quantitative analysis:
  - FID against real zebra test images.
  - ImageNet classifier-based zebra accuracy and confidence.
- Generates report artifacts:
  - charts (`.png`)
  - metrics (`.json`)
  - per-image classifier table (`.csv`)
  - summary report (`.md`)

## Requirements
- Python 3.11+
- [`uv`](https://docs.astral.sh/uv/)

## Run
```bash
uv sync
uv run main.py --num-test 60
```

Optional:
```bash
uv run main.py --num-test 100 --force-rerun
```

## Output
- Report: `artifacts/report.md`
- Metrics JSON: `artifacts/analysis/metrics.json`
- Per-image CSV: `artifacts/analysis/per_image_classifier_scores.csv`
- Sample image grid: `artifacts/charts/sample_grid.png`
- FID chart: `artifacts/charts/fid_comparison.png`
- Accuracy chart: `artifacts/charts/zebra_accuracy.png`
- Raw generated outputs: `artifacts/results/horse2zebra_pretrained/test_latest/images`

## Notes on "accuracy"
CycleGAN is an unpaired translation model, so there is no direct supervised pixel accuracy for this use case. This demo reports:
- **FID** (distribution similarity to real zebra images; lower is better)
- **Classifier domain accuracy** (how often generated outputs are recognized as "zebra" by a pre-trained ImageNet model)

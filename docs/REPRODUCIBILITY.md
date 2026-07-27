# Reproducibility

## Environment

Create the local environment from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The project was developed with Python 3.12 and a CUDA-capable PyTorch environment. The dependency file is intentionally lightweight and does not pin a platform-specific CUDA build. The frozen encoder is `facebook/dinov2-small`; its pretrained weights must already be cached or be obtainable by the installed Transformers stack.

## Fixed manuscript settings

- Backbone: DINOv2-small
- Patch grid: 16 by 16
- Patches per image: 256
- Patch dimension: 384
- Low-rank threshold: `lambda_L = 10`
- Row-sparse threshold: `lambda_S = 8`
- Alternating iterations: 20
- Image aggregation: mean of the top 5 patch scores
- Fusion weight: `alpha = 0.75`
- Default deterministic seed in executed evaluation scripts: 42
- Noise stability seeds: 0, 1, 2, 3, 4, 42, 123, 2026
- Marginal AeBAD bootstrap: 2,000 resamples, seed 42
- Paired AeBAD bootstrap: 5,000 resamples, seed 42

Bottle informed the decomposition thresholds, top-5 aggregation, and fusion weight. The held-out MVTec and AeBAD-S evaluations use those fixed choices.

## Dataset placement

Datasets are not downloaded or redistributed.

MVTec AD categories are expected at:

```text
datasets/mvtec/bottle/
datasets/mvtec/cable/
datasets/mvtec/hazelnut/
datasets/mvtec/metal_nut/
datasets/mvtec/wood/
```

Each category must retain the standard `train/good`, `test`, and `ground_truth` layout.

The current AeBAD-S adapter defaults to:

```text
datasets/aebad/AeBAD/AeBAD/AeBAD_S/
```

with `train/good`, `test`, and `ground_truth` beneath that directory.

## Core reproduction commands

Run all commands from the repository root. These operations may be expensive; the cleanup process does not rerun them.

```powershell
# Build normal memories
python -m scripts.core.build_memory_bank
python -m scripts.core.build_multicategory_memory
python -m scripts.core.build_aebad_memory

# Main evaluations
python -m scripts.core.evaluate_multicategory_shiftsplit
python -m scripts.core.evaluate_heldout_fusion
python -m scripts.core.evaluate_aebad_realshift

# AeBAD uncertainty and defect groups
python -m scripts.analysis.bootstrap_aebad
python -m scripts.analysis.paired_bootstrap_aebad
python -m scripts.analysis.analyze_aebad_defects

# Publication outputs from saved result tables
python -m scripts.core.make_final_publication_figures
python -m scripts.core.make_final_publication_table
```

## Supporting Bottle analyses

These commands consume `results/normal_memory.pt`, produced by `scripts.core.build_memory_bank`:

```powershell
python -m scripts.analysis.evaluate_shift_severities
python -m scripts.analysis.evaluate_noise_seeds
python -m scripts.analysis.evaluate_symmetric_shifts
python -m scripts.analysis.compare_image_scoring_rules
python -m scripts.analysis.evaluate_false_positive_inflation
python -m scripts.analysis.run_ablation
python -m scripts.analysis.evaluate_localization
python -m scripts.analysis.analyze_residual_svd
python -m scripts.analysis.analyze_spatial_sparsity
python -m scripts.analysis.visualize_failure_cases
```

The PatchCore-style DINO coreset is diagnostic rather than a canonical PatchCore reproduction:

```powershell
python -m scripts.analysis.build_patchcore_memory
python -m scripts.analysis.evaluate_patchcore
```

## Outputs and safeguards

- Memory banks are written under `results/memory_banks/` or as ignored `.pt` files under `results/`.
- Result CSVs are written under `results/tables/`.
- Publication plots are written under `results/figures/publication/`.
- Existing result CSVs are the manuscript's source of truth. Do not overwrite them unless intentionally rerunning an experiment and recording its provenance.
- No anomalous test image is used to build a normal memory.

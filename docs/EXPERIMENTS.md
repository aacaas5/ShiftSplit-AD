# Completed Experiments

## Evaluation protocol

MVTec Bottle is the development and diagnostic category. Bottle results informed $\lambda_L=10$, $\lambda_S=8$, 20 decomposition iterations, top-5 image aggregation, and fusion weight $\alpha=0.75$. Bottle is therefore not presented as untouched generalization.

After fixing those choices, Cable, Hazelnut, Metal Nut, and Wood were evaluated as held-out MVTec categories. AeBAD-S was then evaluated with the same decomposition, aggregation, and fusion settings and without AeBAD-specific retuning. This is a transparent exploratory sequence, not a preregistered evaluation.

The controlled synthetic-shift protocol transforms normal test images while keeping defects clean, which isolates false-positive pressure. A separate symmetric protocol transforms both classes. Those protocols answer different questions and should not be merged.

## Datasets

- **MVTec AD:** Bottle, Cable, Hazelnut, Metal Nut, and Wood were evaluated. Bottle was used for development.
- **AeBAD-S:** 521 normal training images produce a $133{,}376\times384$ patch memory. The saved test predictions contain 1,639 images: 490 normal and 1,149 anomalous.

Datasets are not redistributed by this repository.

## Main AeBAD-S result

| Method | AUROC | AUPRC |
|---|---:|---:|
| Raw residual | 0.6780 | 0.8052 |
| Fusion ($\alpha=0.75$) | 0.7084 | 0.8253 |
| S-only ShiftSplit | **0.7294** | **0.8465** |

For S-only minus raw, the paired-bootstrap AUROC difference is +0.0514 with a 95% interval of [0.0238, 0.0808]. The paired AUPRC difference is +0.0412 with [0.0170, 0.0650]. Marginal intervals use 2,000 bootstrap resamples; direct paired comparisons use 5,000 resamples.

## Held-out MVTec result

| Condition | Raw | S-only | Fusion |
|---|---:|---:|---:|
| Clean mean AUROC | **0.9890** | 0.9133 | 0.9740 |
| Noise-20 mean AUROC | **0.9877** | 0.8931 | 0.9626 |

Raw residual scoring remains strongest on average. Fusion recovers much of the S-only loss but does not surpass raw scoring on the held-out mean.

## Important negative evidence

- AeBAD-S breakdown AUROC falls from 0.8894 raw to 0.7796 S-only; AUPRC falls from 0.7931 to 0.6803.
- Mean Bottle localization drops from 0.9815 to 0.8964 pixel AUROC and from 0.7357 to 0.3951 pixel AUPRC under S-only scoring.
- Across all five evaluated MVTec categories, including Bottle, clean mean AUROC is 0.9912 raw versus 0.9272 S-only.
- Bottle development dependence limits claims of untouched generalization.

These failures support the manuscript's central conclusion: structured residual filtering may suppress domain-induced evidence, but it can also remove genuine defect information.

## Additional completed analyses

- Bottle severity sweeps and eight noise seeds
- Symmetric noise evaluation
- False-positive inflation at a clean-normal threshold
- Component and aggregation ablations
- Residual singular-value and spatial-concentration diagnostics
- PatchCore-style DINO coreset diagnostic
- AeBAD-S marginal and paired bootstrap analyses
- AeBAD-S defect-type breakdown
- Bottle localization and failure-case visualization

## Result provenance

Saved CSV files under `results/tables/` are the source of truth for reported values. The manuscript-to-file mapping is recorded in `paper/RESULTS_PROVENANCE.md`. Publication figures under `results/figures/publication/` are generated from those saved tables.

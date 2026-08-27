# Results provenance

The LaTeX manuscript was checked against generated files rather than copied from the earlier Markdown draft.

| Manuscript content | Source file |
|---|---|
| AeBAD-S overall AUROC/AUPRC | `results/tables/aebad_realshift_results.csv` |
| Marginal bootstrap intervals | `results/tables/aebad_bootstrap_ci.csv` |
| Paired method differences | `results/tables/aebad_paired_bootstrap.csv` |
| AeBAD-S test counts | `results/tables/aebad_realshift_predictions.csv` |
| AeBAD-S defect types | `results/tables/aebad_defect_breakdown.csv` |
| Held-out MVTec fusion | `results/tables/heldout_fusion_results.csv` |
| Five-category means | `results/tables/multicategory_shiftsplit_results.csv` |
| Bottle component ablation | `results/tables/ablation_results.csv` |
| Bottle image aggregation | `results/tables/image_scoring_comparison.csv` |
| Noise-seed stability | `results/tables/noise_seed_stability.csv` |
| Symmetric shifts | `results/tables/symmetric_shift_results.csv` |
| False-positive inflation | `results/tables/false_positive_inflation.csv` |
| Residual structure | `results/tables/dataset_structure_summary.csv` |
| Localization | `results/tables/localization_results.csv` |

The localization script prints pooled pixel metrics but does not save them in the CSV. The earlier draft records pooled values, but the paper tables use means of the 63 saved per-image rows: Raw/S-only pixel AUROC 0.9815/0.8964 and AUPRC 0.7357/0.3951. This choice keeps the reported numeric table independently reproducible from the saved artifact.

# Results layout

- `tables/`: small CSV outputs from actual experiment runs.
- `figures/`: diagnostic and paper figures generated from real outputs.
- `cache/`: regenerable category/condition/model-aware tensors; ignored by Git.
- `memory_banks/`: large category-specific normal memories; ignored by Git.
- `raw/<experiment>/metadata.json`: optional run metadata including UTC timestamp, Git hash when available, category, seed, model, parameters, shift, and scoring rule.

Do not add an output unless its computation actually ran. Existing verified tables and figures are preserved.

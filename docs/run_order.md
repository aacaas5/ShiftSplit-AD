# Recommended Run Order

The maintained reproduction commands live under `scripts/core/` and `scripts/analysis/`. Run them from the repository root and inspect each output before continuing.

1. Build the required normal memory with `python -m scripts.core.build_memory_bank`, `python -m scripts.core.build_multicategory_memory`, or `python -m scripts.core.build_aebad_memory`.
2. Run the corresponding main evaluation under `scripts.core`.
3. Run uncertainty, defect-type, ablation, or diagnostic commands under `scripts.analysis` only after their required prediction or memory files exist.
4. Generate publication summaries last, from the saved CSV files.

The complete command list, dataset placement, fixed settings, and seed information are in `docs/REPRODUCIBILITY.md`. Files under `scripts/archive/` are retained for provenance and are not the recommended workflow.

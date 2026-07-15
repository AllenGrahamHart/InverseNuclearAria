# Saved experimental artifacts

This directory is the retained, reproducible snapshot behind the manuscript.
It contains the final runs for seeds 0, 1, and 2; exploratory smoke-test outputs
are intentionally omitted.

- `<case>_seed<seed>.json` contains scalar metrics and run provenance.
- `<case>_seed<seed>.npz` contains histories, observations, validation values,
  predictions, and geometry snapshots.
- `checkpoints/<case>_seed<seed>.pt` contains the compact trained state and
  inverse parameters.
- `*_reference.npz` contains independently generated numerical truth.
- `*_reference_convergence.json` records forward-solver refinement checks.
- `robustness_summary.json` and `robustness_rows.tex` drive the three-seed table.
- `precision_check.json` records fixed-weight float64 reevaluations.
- `artifact_audit.json` records metrics recomputed directly from saved arrays.

Run `make validate` at the repository root to regenerate derived summaries,
figures, the manuscript, and the audit without repeating training. See
[`docs/REPRODUCIBILITY.md`](../docs/REPRODUCIBILITY.md) for the complete
provenance and commands.

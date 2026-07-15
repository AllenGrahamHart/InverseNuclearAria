# Reproducing the four inverse experiments

All paths below are relative to the project root. The saved `results/*.npz`,
`results/*.json`, and `results/checkpoints/*.pt` files are sufficient to audit
the manuscript and regenerate its figures without repeating training.

For a single end-to-end validation of the retained artifacts, generated
figures, and manuscript, run `make validate` after installing the environment
and a TeX distribution. The remaining sections give the individual commands
and the full provenance.

## Environment

The recorded local environment used:

- Python 3.12 managed by `uv`;
- PyTorch 2.13.0+cpu locally;
- NumPy 2.5.1, SciPy 1.18.0, and Matplotlib 3.11.0;
- float64 for the toy and diffusion inverse runs;
- TeX Live 2023 with `latexmk`, pdfLaTeX, and BibTeX.

The Modal image is specified completely in `modal_runner.py`: Debian slim with
Python 3.12, NumPy, SciPy, Matplotlib, and PyTorch installed by `pip`; four CPU
cores, 16 GiB RAM, and an automatically assigned CUDA GPU. The recorded remote
runs used PyTorch 2.13.0+cu130 and float32. Modal authentication uses the local
profile; no credential is read by project code or stored in an artifact.

Install the locked local environment:

```bash
uv sync
uv run python -c "import torch,numpy,scipy,matplotlib; print(torch.__version__, numpy.__version__, scipy.__version__, matplotlib.__version__)"
```

## Independent forward references

Generate all three numerical references and their refinement JSON files:

```bash
uv run python run_experiments.py references
```

The stages can instead be run separately:

```bash
uv run python -m inverse_study.diffusion --reference-only
uv run python -m inverse_study.transport_reference
uv run python -m inverse_study.criticality_reference
```

The diffusion module's command-line interface uses `--reference-only`; the two
transport reference modules generate their full refinement studies when no
spatial/angular sizes are supplied. Retained references are:

- diffusion: second-order five-point differences, 161 by 161 nodes;
- transient transport: first-order upwind finite volume, 121 by 121 cells,
  32 midpoint ordinates, 165 time steps;
- criticality: cell-centred upwind S_N sweeps with converged scattering and
  power iterations, 41 by 41 cells and 16 ordinates.

Convergence data are in `results/*_reference_convergence.json`. On the test
machine, expect a few minutes for the complete refinement suite; memory is
dominated by the transient angular/time output.

## Principal inverse runs

Local CPU runs:

```bash
uv run python -m inverse_study.toy --seed 0 --iterations 5000 --no-figures
uv run python -m inverse_study.diffusion --seed 0 --iterations 3000 --no-figures
```

Recorded training times were 132 s (toy) and 165 s (diffusion). The toy selects
the minimum empirical-loss iterate before reporting test metrics; its full
history still records the late Adam excursion.

Upload the independent references to the persistent Modal volume, then run the
phase-space inversions:

```bash
uvx modal volume put --force inverse-pinn-study-artifacts results/transport_reference.npz /results/transport_reference.npz
uvx modal volume put --force inverse-pinn-study-artifacts results/criticality_reference.npz /results/criticality_reference.npz
uvx modal run modal_runner.py --case transport --seed 0 --iterations 6000
uvx modal run modal_runner.py --case criticality --seed 0 --iterations 2500
```

Recorded GPU training times were 63.6 s and 31.8 s, excluding image startup.
Retrieve the remote result directory (this also retrieves checkpoints):

```bash
uvx modal volume get --force inverse-pinn-study-artifacts results results
```

## Robustness seeds

The local robustness budgets were:

```bash
uv run python -m inverse_study.toy --seed 1 --iterations 3000 --no-figures
uv run python -m inverse_study.toy --seed 2 --iterations 3000 --no-figures
uv run python -m inverse_study.diffusion --seed 1 --iterations 1800 --no-figures
uv run python -m inverse_study.diffusion --seed 2 --iterations 1800 --no-figures
```

The Modal robustness jobs were:

```bash
uvx modal run modal_runner.py --case transport --seed 1 --iterations 5000
uvx modal run modal_runner.py --case transport --seed 2 --iterations 5000
uvx modal run modal_runner.py --case criticality --seed 1 --iterations 2000
uvx modal run modal_runner.py --case criticality --seed 2 --iterations 2000
uvx modal volume get --force inverse-pinn-study-artifacts results results
```

Seeds 0, 1, and 2 initialise Python, NumPy, and PyTorch. Random interior
collocation batches are resampled on every iteration. GPU arithmetic can have
minor platform-dependent nondeterminism, so bit-for-bit histories are not
promised; the saved outputs are the provenance for the reported values.

## Metrics, precision check, figures, and manuscript

Rebuild the machine-readable robustness summary and the TeX row file:

```bash
uv run python -m inverse_study.summary
```

Promote the saved GPU weights to float64 and reevaluate the reported observables
on the CPU:

```bash
uv run python -m inverse_study.precision_check
```

This checks output-evaluation roundoff at a fixed trained point. It is not a
claim that independent float32 and float64 optimisation paths are equal.

Recompute the headline metrics from the NPZ arrays and check that all required
artifacts exist:

```bash
uv run python -m inverse_study.audit
```

Regenerate all twelve PDF figures from the representative saved arrays and
checkpoints:

```bash
uv run python run_experiments.py plots --seed 0
```

Compile the note, including BibTeX and cross-reference passes:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error inverse_pinn_study.tex
```

The expected final document is `inverse_pinn_study.pdf`. A clean compilation
has no missing figures, undefined references, or undefined citations.

## Artifact map

- `results/<case>_seed<seed>.json`: scalar metrics and run provenance.
- `results/<case>_seed<seed>.npz`: component histories, validation predictions,
  observations, and geometry snapshots.
- `results/checkpoints/<case>_seed<seed>.pt`: compact trained state and inverse
  parameters.
- `results/*_reference.npz`: independent numerical truth.
- `results/*_reference_convergence.json`: refinement comparisons.
- `results/robustness_summary.json`: three-seed aggregate statistics.
- `results/precision_check.json`: float64 reevaluation comparison.
- `results/artifact_audit.json`: recomputed-metric and required-artifact audit.
- `figures/*.pdf`: publication figures consumed by the manuscript.

No source or command contains an absolute path to the previous Claude
environment. `INVERSE_STUDY_ROOT` is used only by the Modal runner to direct
remote output into its mounted persistent volume.

# Neural residual minimisation for four planar inverse problems

This repository accompanies a computational note on four synthetic inverse
problems of increasing complexity. Each problem is posed on a two-dimensional
spatial domain. The unknown state is represented by a smooth neural trial
function, while unknown boundaries are restricted to low-order radial Fourier
families. Training is therefore best viewed as finite-dimensional,
PDE-constrained residual minimisation rather than as a black-box prediction
task.

[Read the compiled note](inverse_pinn_study.pdf) ·
[View the TeX source](inverse_pinn_study.tex) ·
[Reproduce the experiments](docs/REPRODUCIBILITY.md)

## Experiments

| Case | Recovered quantity | Synthetic truth | Seed-0 state error |
|---|---|---|---:|
| Elliptic toy problem | Outer boundary and field | Analytic manufactured solution | 3.57% |
| Neutron diffusion | Source region and intensity | Independent finite-difference solve | 1.34% |
| Transient angular transport | Source region and intensity | Independent finite-volume $S_N$ solve | 3.79% |
| Transport criticality | Fissile region and $k_{\mathrm{eff}}$ | Independent $S_N$ eigenvalue solve | 7.98% |

These are controlled, noise-free proof-of-concept calculations. They establish
recovery for the stated restricted targets, not uniqueness for unrestricted
inverse transport. Three-seed summaries, reference-refinement checks, loss
histories, and the limitations of the experiments are reported in the note.

## Repository layout

```text
inverse_pinn_study.tex/.bib/.pdf  manuscript source and compiled note
inverse_study/                    models, reference solvers, training and audits
run_experiments.py                local orchestration entry point
modal_runner.py                   optional Modal GPU launcher
figures/                          twelve publication figures
results/                          saved references, runs, checkpoints and audits
docs/                             detailed reproduction guide and study brief
source_material/                  original public project inputs and legacy toy code
```

The unpublished `SDEparticlephysics` working document mentioned in the note is
not distributed. A local copy may be kept under `source_material/private/`,
which is deliberately ignored by Git.

## Quick start

The locked environment uses Python 3.11 or later and
[`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
uv run python -m inverse_study.audit
```

The saved artifacts are sufficient for the audit and for regenerating all
figures; repeating the optimisation is not required. To rebuild the generated
summaries, figures, audit, and manuscript in one pass, install a TeX
distribution with `latexmk` and run:

```bash
make validate
```

Full training commands, reference-solver resolutions, Modal instructions,
expected runtimes, and the artifact map are in
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Reproducibility and data

Final results for seeds 0, 1, and 2 are committed, including compact PyTorch
checkpoints. The largest single artifact is the transient reference solution
(about 17 MB), below GitHub's ordinary per-file limit. Future substantially
larger ensembles should be placed in a GitHub Release or an external data
archive rather than accumulated in Git history.

The repository contains no Modal or GitHub credentials. Modal uses the caller's
local authenticated profile at run time.

## Licence

No reuse licence has yet been assigned. Until the repository owner selects one,
the code, note, and data remain subject to the default copyright terms.

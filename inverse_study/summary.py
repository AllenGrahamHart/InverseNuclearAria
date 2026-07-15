"""Consolidate repeated-run metrics into machine- and TeX-readable tables."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .common import RESULTS, ensure_dirs, save_json


CASES = {
    "toy": {
        "label": "Toy free boundary",
        "geometry": "boundary_rms",
        "state": "field_relative_l2",
        "data": "dirichlet_relative_l2",
        "parameter": "a0_relative_error",
    },
    "diffusion": {
        "label": "Diffusion source",
        "geometry": "geometry_rms",
        "state": "field_relative_l2",
        "data": "leakage_relative_l2",
        "parameter": "intensity_relative_error",
    },
    "transport": {
        "label": "Transient transport source",
        "geometry": "geometry_rms",
        "state": "final_scalar_relative_l2",
        "data": "outgoing_relative_l2",
        "parameter": "intensity_relative_error",
    },
    "criticality": {
        "label": "Criticality geometry",
        "geometry": "geometry_rms",
        "state": "scalar_flux_relative_l2",
        "data": "outgoing_relative_l2",
        "parameter": "k_eff_error_pcm",
    },
}


def _load(case: str, seed: int) -> dict[str, object]:
    return json.loads((RESULTS / f"{case}_seed{seed}.json").read_text())


def _stats(values: list[float]) -> dict[str, float]:
    data = np.asarray(values, dtype=float)
    return {
        "mean": float(data.mean()),
        "sample_std": float(data.std(ddof=1)),
        "min": float(data.min()),
        "max": float(data.max()),
    }


def build() -> dict[str, object]:
    ensure_dirs()
    summary: dict[str, object] = {
        "seeds": [0, 1, 2],
        "note": (
            "Seed 0 is the representative run. Seeds 1 and 2 use the stated "
            "shorter robustness budgets for the three realistic models."
        ),
        "cases": {},
    }
    rows: list[str] = []
    for case, spec in CASES.items():
        runs = [_load(case, seed) for seed in range(3)]
        metrics = {
            role: _stats([float(run[key]) for run in runs])
            for role, key in spec.items()
            if role not in {"label"}
        }
        summary["cases"][case] = {
            "label": spec["label"],
            "metric_keys": {key: value for key, value in spec.items() if key != "label"},
            "runs": runs,
            "statistics": metrics,
        }

        def percent(role: str) -> str:
            stat = metrics[role]
            return rf"${100.0 * stat['mean']:.2f}\mathbin{{\pm}}{100.0 * stat['sample_std']:.2f}$"

        parameter = metrics["parameter"]
        parameter_text = (
            rf"${parameter['mean']:.1f}\mathbin{{\pm}}{parameter['sample_std']:.1f}$ pcm"
            if case == "criticality"
            else percent("parameter")
        )
        rows.append(
            " & ".join(
                [
                    str(spec["label"]),
                    rf"${metrics['geometry']['mean']:.3f}\mathbin{{\pm}}{metrics['geometry']['sample_std']:.3f}$",
                    percent("state"),
                    percent("data"),
                    parameter_text,
                ]
            )
            + r" \\"
        )

    save_json(RESULTS / "robustness_summary.json", summary)
    latex = "\n".join(rows) + "\n"
    (RESULTS / "robustness_rows.tex").write_text(latex)
    return summary


def main() -> None:
    summary = build()
    for case, data in summary["cases"].items():
        print(case, data["statistics"])


if __name__ == "__main__":
    main()

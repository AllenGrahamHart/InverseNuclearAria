"""Recompute reported metrics from saved arrays and verify final artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import criticality, diffusion, toy, transport
from .common import FIGURES, RESULTS, ROOT, radial_series_np, relative_l2, save_json
from .criticality_reference import TRUE_A0 as C_A0
from .criticality_reference import TRUE_COS as C_COS
from .criticality_reference import TRUE_SIN as C_SIN
from .diffusion import TRUE_A0 as D_A0
from .diffusion import TRUE_COS as D_COS
from .diffusion import TRUE_INTENSITY as D_INTENSITY
from .diffusion import TRUE_SIN as D_SIN
from .transport_reference import TRUE_A0 as T_A0
from .transport_reference import TRUE_COS as T_COS
from .transport_reference import TRUE_INTENSITY as T_INTENSITY
from .transport_reference import TRUE_SIN as T_SIN


def _json(case: str) -> dict[str, float]:
    return json.loads((RESULTS / f"{case}_seed0.json").read_text())


def _geometry(data: np.lib.npyio.NpzFile, a0: float, cosine: np.ndarray, sine: np.ndarray) -> float:
    theta = np.linspace(0.0, 2.0 * np.pi, 1000, endpoint=False)
    truth = radial_series_np(theta, a0, cosine, sine)[0]
    prediction = radial_series_np(theta, float(data["a0"]), data["cosine"], data["sine"])[0]
    return float(np.sqrt(np.mean((prediction - truth) ** 2)))


def recompute() -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    data = np.load(RESULTS / "toy_seed0.npz")
    result["toy"] = {
        "boundary_rms": _geometry(data, toy.TRUE_A0, toy.TRUE_COS, toy.TRUE_SIN),
        "field_relative_l2": relative_l2(data["evaluation_pred"], data["evaluation_true"]),
        "dirichlet_relative_l2": relative_l2(data["g_pred"], data["g_true"]),
        "neumann_relative_l2": relative_l2(data["h_pred"], data["h_true"]),
        "a0_relative_error": abs(float(data["a0"]) - toy.TRUE_A0) / toy.TRUE_A0,
    }

    data = np.load(RESULTS / "diffusion_seed0.npz")
    result["diffusion"] = {
        "geometry_rms": _geometry(data, D_A0, D_COS, D_SIN),
        "field_relative_l2": relative_l2(data["validation_pred"], data["validation_truth"]),
        "leakage_relative_l2": relative_l2(data["leakage_pred"], data["leakage_true"]),
        "sensor_relative_l2": relative_l2(data["sensor_pred"], data["sensor_true"]),
        "intensity_relative_error": abs(float(data["intensity"]) - D_INTENSITY) / D_INTENSITY,
    }

    data = np.load(RESULTS / "transport_seed0.npz")
    result["transport"] = {
        "geometry_rms": _geometry(data, T_A0, T_COS, T_SIN),
        "final_scalar_relative_l2": relative_l2(data["scalar_pred"][-1], data["scalar_true"][-1]),
        "outgoing_relative_l2": relative_l2(data["outgoing_pred"], data["outgoing_true"]),
        "sensor_relative_l2": relative_l2(data["sensor_pred"], data["sensor_true"]),
        "intensity_relative_error": abs(float(data["intensity"]) - T_INTENSITY) / T_INTENSITY,
    }

    data = np.load(RESULTS / "criticality_seed0.npz")
    truth = np.load(RESULTS / "criticality_reference.npz")
    k_true = float(truth["k_eff"])
    result["criticality"] = {
        "geometry_rms": _geometry(data, C_A0, C_COS, C_SIN),
        "scalar_flux_relative_l2": relative_l2(data["scalar_pred"], data["scalar_true"]),
        "fission_source_relative_l2": relative_l2(data["fission_pred"], data["fission_true"]),
        "outgoing_relative_l2": relative_l2(data["outgoing_pred"], data["outgoing_true"]),
        "k_eff_absolute_error": abs(float(data["k_eff"]) - k_true),
        "k_eff_error_pcm": 1.0e5 * abs(float(data["k_eff"]) - k_true) / k_true,
    }
    return result


def main() -> None:
    recomputed = recompute()
    discrepancies: dict[str, dict[str, float]] = {}
    for case, values in recomputed.items():
        recorded = _json(case)
        discrepancies[case] = {key: abs(value - float(recorded[key])) for key, value in values.items()}

    figure_names = [
        f"{case}_{suffix}.pdf"
        for case in ("toy", "diffusion", "transport", "criticality")
        for suffix in ("geometry_state", "observations", "diagnostics")
    ]
    missing = [str(FIGURES / name) for name in figure_names if not (FIGURES / name).is_file()]
    required = [
        ROOT / "inverse_pinn_study.tex",
        ROOT / "inverse_pinn_study.pdf",
        ROOT / "docs" / "REPRODUCIBILITY.md",
    ]
    missing.extend(str(path) for path in required if not path.is_file())
    maximum = max(value for case in discrepancies.values() for value in case.values())
    report = {
        "maximum_metric_absolute_discrepancy": maximum,
        "metric_discrepancies": discrepancies,
        "missing_artifacts": missing,
        "passed": maximum < 1.0e-6 and not missing,
    }
    save_json(RESULTS / "artifact_audit.json", report)
    print(report)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

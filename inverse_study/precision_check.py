"""Re-evaluate GPU-trained transport checkpoints in float64 on the CPU."""

from __future__ import annotations

import numpy as np
import torch

from .common import CHECKPOINTS, RESULTS, relative_l2, save_json
from .criticality import CriticalityField, _evaluate_outgoing as criticality_outgoing
from .criticality import _evaluate_scalar as criticality_scalar
from .criticality import _flatten_outgoing as criticality_observations
from .transport import TransportField, _evaluate_outgoing as transport_outgoing
from .transport import _evaluate_scalar as transport_scalar
from .transport import _flatten_outgoing as transport_observations


def _transport() -> dict[str, float]:
    checkpoint = torch.load(CHECKPOINTS / "transport_seed0.pt", map_location="cpu", weights_only=False)
    model = TransportField(float(checkpoint["scale"]))
    model.load_state_dict(checkpoint["model"])
    model.double().eval()
    reference = np.load(RESULTS / "transport_reference.npz")
    saved = np.load(RESULTS / "transport_seed0.npz")
    grid = saved["grid"]
    xx, yy = np.meshgrid(grid, grid)
    points = np.stack((xx.ravel(), yy.ravel()), axis=1)
    directions, weights = reference["directions"], reference["weights"]
    scalar64 = np.stack(
        [
            transport_scalar(
                model,
                points,
                np.full(len(points), time),
                directions,
                weights,
                torch.device("cpu"),
                torch.float64,
            ).reshape(xx.shape)
            for time in saved["selected_times"]
        ]
    )
    observation = transport_observations(reference)
    outgoing64 = transport_outgoing(model, observation, torch.device("cpu"), torch.float64)
    return {
        "scalar_float64_vs_saved_float32_relative_l2": relative_l2(scalar64, saved["scalar_pred"]),
        "outgoing_float64_vs_saved_float32_relative_l2": relative_l2(outgoing64, saved["outgoing_pred"]),
    }


def _criticality() -> dict[str, float]:
    checkpoint = torch.load(CHECKPOINTS / "criticality_seed0.pt", map_location="cpu", weights_only=False)
    model = CriticalityField(float(checkpoint["scale"]))
    model.load_state_dict(checkpoint["model"])
    model.double().eval()
    reference = np.load(RESULTS / "criticality_reference.npz")
    saved = np.load(RESULTS / "criticality_seed0.npz")
    grid = saved["grid"]
    xx, yy = np.meshgrid(grid, grid)
    points = np.stack((xx.ravel(), yy.ravel()), axis=1)
    scalar64 = criticality_scalar(
        model,
        points,
        reference["directions"],
        reference["weights"],
        torch.device("cpu"),
        torch.float64,
    ).reshape(xx.shape)
    observation = criticality_observations(reference)
    outgoing64 = criticality_outgoing(model, observation, torch.device("cpu"), torch.float64)
    return {
        "scalar_float64_vs_saved_float32_relative_l2": relative_l2(scalar64, saved["scalar_pred"]),
        "outgoing_float64_vs_saved_float32_relative_l2": relative_l2(outgoing64, saved["outgoing_pred"]),
    }


def main() -> None:
    result = {
        "interpretation": (
            "The trained float32 weights were promoted and their reported observables "
            "were re-evaluated in float64. This checks evaluation roundoff, not equality "
            "of independently trained non-convex optimisation trajectories."
        ),
        "transport": _transport(),
        "criticality": _criticality(),
    }
    save_json(RESULTS / "precision_check.json", result)
    print(result)


if __name__ == "__main__":
    main()

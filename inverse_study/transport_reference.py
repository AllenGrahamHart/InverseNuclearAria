"""Independent discrete-ordinates reference solver for Experiment III."""

from __future__ import annotations

import argparse
import math

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .common import RESULTS, ensure_dirs, relative_l2, save_json, smooth_indicator_np, star_level_np


SIGMA_TOTAL = 1.20
SIGMA_SCATTER = 0.65
NU_SIGMA_FISSION = 0.15
SPEED = 1.0
TRUE_INTENSITY = 4.0
INTERFACE_WIDTH = 0.045
TRUE_A0 = 0.40
TRUE_COS = np.array([0.060, 0.030, 0.0, -0.016])
TRUE_SIN = np.array([-0.020, 0.0, 0.025, 0.0])
FINAL_TIME = 0.80


def angular_rule(n_angle: int) -> tuple[np.ndarray, np.ndarray]:
    alpha = 2.0 * np.pi * (np.arange(n_angle) + 0.5) / n_angle
    directions = np.stack((np.cos(alpha), np.sin(alpha)), axis=1)
    weights = np.full(n_angle, 2.0 * np.pi / n_angle)
    return directions, weights


def source_profile(time: float) -> float:
    return 1.0 - math.exp(-7.0 * time)


def _streaming_derivative(field: np.ndarray, velocity: float, axis: int, dx: float) -> np.ndarray:
    derivative = np.empty_like(field)
    if axis == 1:
        if velocity >= 0.0:
            derivative[:, 0] = field[:, 0] / dx
            derivative[:, 1:] = (field[:, 1:] - field[:, :-1]) / dx
        else:
            derivative[:, -1] = -field[:, -1] / dx
            derivative[:, :-1] = (field[:, 1:] - field[:, :-1]) / dx
    else:
        if velocity >= 0.0:
            derivative[0, :] = field[0, :] / dx
            derivative[1:, :] = (field[1:, :] - field[:-1, :]) / dx
        else:
            derivative[-1, :] = -field[-1, :] / dx
            derivative[:-1, :] = (field[1:, :] - field[:-1, :]) / dx
    return derivative


def solve(n_space: int = 61, n_angle: int = 16, final_time: float = FINAL_TIME) -> dict[str, np.ndarray | float]:
    """First-order upwind finite-volume/S_N solution on cell centres."""
    dx = 2.0 / n_space
    grid = -1.0 + dx * (np.arange(n_space) + 0.5)
    xx, yy = np.meshgrid(grid, grid)
    indicator = smooth_indicator_np(
        star_level_np(xx, yy, TRUE_A0, TRUE_COS, TRUE_SIN), INTERFACE_WIDTH
    )
    directions, weights = angular_rule(n_angle)
    stable_dt = 0.42 * dx / (np.max(np.sum(np.abs(directions), axis=1)) + SIGMA_TOTAL * dx)
    n_steps = int(np.ceil(final_time / stable_dt))
    dt = final_time / n_steps
    times = np.linspace(0.0, final_time, n_steps + 1)
    angular = np.zeros((n_angle, n_space, n_space), dtype=np.float64)
    scalar_flux = np.zeros((n_steps + 1, n_space, n_space), dtype=np.float32)
    outgoing = np.full((n_steps + 1, 4, n_angle, n_space), np.nan, dtype=np.float32)
    snapshot_indices = np.array((n_steps // 2, n_steps), dtype=int)
    angular_snapshots: list[np.ndarray] = []

    def record_trace(time_index: int, state: np.ndarray) -> None:
        for angle, (mu, eta) in enumerate(directions):
            if mu < 0.0:
                outgoing[time_index, 0, angle, :] = np.maximum(
                    1.5 * state[angle, :, 0] - 0.5 * state[angle, :, 1], 0.0
                )
            if mu > 0.0:
                outgoing[time_index, 1, angle, :] = np.maximum(
                    1.5 * state[angle, :, -1] - 0.5 * state[angle, :, -2], 0.0
                )
            if eta < 0.0:
                outgoing[time_index, 2, angle, :] = np.maximum(
                    1.5 * state[angle, 0, :] - 0.5 * state[angle, 1, :], 0.0
                )
            if eta > 0.0:
                outgoing[time_index, 3, angle, :] = np.maximum(
                    1.5 * state[angle, -1, :] - 0.5 * state[angle, -2, :], 0.0
                )

    record_trace(0, angular)

    production = SIGMA_SCATTER + NU_SIGMA_FISSION
    for step in range(n_steps):
        scalar = np.tensordot(weights, angular, axes=(0, 0))
        isotropic_collision = production * scalar / (2.0 * np.pi)
        isotropic_source = TRUE_INTENSITY * indicator * source_profile(times[step]) / (2.0 * np.pi)
        updated = np.empty_like(angular)
        for angle, (mu, eta) in enumerate(directions):
            stream = mu * _streaming_derivative(angular[angle], mu, 1, dx)
            stream += eta * _streaming_derivative(angular[angle], eta, 0, dx)
            rhs = -stream - SIGMA_TOTAL * angular[angle] + isotropic_collision + isotropic_source
            updated[angle] = np.maximum(angular[angle] + SPEED * dt * rhs, 0.0)
        angular = updated
        scalar_flux[step + 1] = np.tensordot(weights, angular, axes=(0, 0)).astype(np.float32)
        record_trace(step + 1, angular)
        if step + 1 in snapshot_indices:
            angular_snapshots.append(angular.astype(np.float32).copy())

    return {
        "n_space": np.array(n_space),
        "n_angle": np.array(n_angle),
        "grid": grid,
        "directions": directions,
        "weights": weights,
        "times": times,
        "dt": np.array(dt),
        "indicator": indicator.astype(np.float32),
        "snapshot_indices": snapshot_indices,
        "angular_snapshots": np.stack(angular_snapshots),
        "scalar_flux": scalar_flux,
        "outgoing": outgoing,
    }


def _integrated_outgoing(solution: dict[str, np.ndarray | float]) -> np.ndarray:
    outgoing = np.asarray(solution["outgoing"])
    directions = np.asarray(solution["directions"])
    weights = np.asarray(solution["weights"])
    normals = np.array(((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)))
    result = np.zeros((outgoing.shape[0], 4, outgoing.shape[-1]))
    for side, normal in enumerate(normals):
        cosine = directions @ normal
        mask = cosine > 0.0
        result[:, side] = np.nansum(
            outgoing[:, side, mask, :] * (weights[mask] * cosine[mask])[None, :, None],
            axis=1,
        )
    return result


def generate_reference() -> dict[str, float]:
    ensure_dirs()
    # Separate spatial and angular refinements.  Keeping the angle set fixed in
    # the spatial sequence avoids conflating two discretisation errors.
    configurations = ((61, 32), (91, 32), (121, 16), (121, 24), (121, 32))
    solutions = {configuration: solve(*configuration) for configuration in configurations}
    finest = solutions[configurations[-1]]
    fine_grid = np.asarray(finest["grid"])
    fine_scalar = np.asarray(finest["scalar_flux"])[-1]
    fine_outgoing = _integrated_outgoing(finest)
    fine_times = np.asarray(finest["times"])
    convergence: dict[str, float | str | list[list[int]]] = {
        "method": "explicit first-order upwind finite volume with midpoint S_N quadrature",
        "configurations": [list(item) for item in configurations],
    }
    yy, xx = np.meshgrid(fine_grid, fine_grid, indexing="ij")
    for configuration in configurations[:-1]:
        coarse = solutions[configuration]
        interpolator = RegularGridInterpolator(
            (np.asarray(coarse["grid"]), np.asarray(coarse["grid"])),
            np.asarray(coarse["scalar_flux"])[-1],
            bounds_error=False,
            fill_value=None,
        )
        coarse_scalar = interpolator(np.stack((yy.ravel(), xx.ravel()), axis=1)).reshape(fine_scalar.shape)
        convergence[f"final_scalar_{configuration[0]}x{configuration[1]}_to_121x32"] = relative_l2(coarse_scalar, fine_scalar)

        coarse_leakage = _integrated_outgoing(coarse)
        coarse_s = np.asarray(coarse["grid"])
        coarse_t = np.asarray(coarse["times"])
        leakage_on_fine = np.empty_like(fine_outgoing)
        for side in range(4):
            spatial = np.stack(
                [np.interp(fine_grid, coarse_s, coarse_leakage[t, side]) for t in range(len(coarse_t))]
            )
            for position in range(len(fine_grid)):
                leakage_on_fine[:, side, position] = np.interp(
                    fine_times, coarse_t, spatial[:, position]
                )
        convergence[f"leakage_{configuration[0]}x{configuration[1]}_to_121x32"] = relative_l2(leakage_on_fine, fine_outgoing)

    np.savez_compressed(RESULTS / "transport_reference.npz", **finest)
    save_json(RESULTS / "transport_reference_convergence.json", convergence)
    return {key: value for key, value in convergence.items() if isinstance(value, float)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-space", type=int)
    parser.add_argument("--n-angle", type=int)
    args = parser.parse_args()
    if args.n_space and args.n_angle:
        ensure_dirs()
        result = solve(args.n_space, args.n_angle)
        np.savez_compressed(RESULTS / f"transport_reference_{args.n_space}_{args.n_angle}.npz", **result)
    else:
        print(generate_reference())


if __name__ == "__main__":
    main()

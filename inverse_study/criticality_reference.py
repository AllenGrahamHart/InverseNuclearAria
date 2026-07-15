"""Independent power-iteration/S_N reference solver for Experiment IV."""

from __future__ import annotations

import argparse

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import factorized

from .common import RESULTS, ensure_dirs, relative_l2, save_json, smooth_indicator_np, star_level_np
from .transport_reference import angular_rule


SIGMA_TOTAL = 1.00
SIGMA_SCATTER = 0.55
NU_SIGMA_FISSION = 2.35
INTERFACE_WIDTH = 0.040
TRUE_A0 = 0.52
TRUE_COS = np.array([0.070, -0.025, 0.0, 0.018])
TRUE_SIN = np.array([0.020, 0.0, -0.030, 0.0])


def _streaming_matrix(n: int, velocity: float, dx: float):
    diagonal = np.full(n, abs(velocity) / dx)
    if velocity >= 0.0:
        return diags((-np.full(n - 1, velocity / dx), diagonal), (-1, 0), shape=(n, n))
    return diags((diagonal, np.full(n - 1, velocity / dx)), (0, 1), shape=(n, n))


def solve(
    n_space: int = 41,
    n_angle: int = 16,
    outer_tolerance: float = 2.0e-9,
    inner_tolerance: float = 2.0e-10,
) -> dict[str, np.ndarray | float]:
    """Power iteration with converged scattering source iterations."""
    dx = 2.0 / n_space
    grid = -1.0 + dx * (np.arange(n_space) + 0.5)
    xx, yy = np.meshgrid(grid, grid)
    indicator = smooth_indicator_np(
        star_level_np(xx, yy, TRUE_A0, TRUE_COS, TRUE_SIN), INTERFACE_WIDTH
    )
    directions, weights = angular_rule(n_angle)
    identity = eye(n_space, format="csc")
    solvers = []
    for mu, eta in directions:
        streaming = kron(identity, _streaming_matrix(n_space, mu, dx))
        streaming += kron(_streaming_matrix(n_space, eta, dx), identity)
        operator = streaming + SIGMA_TOTAL * eye(n_space * n_space, format="csc")
        solvers.append(factorized(operator.tocsc()))

    angular = np.ones((n_angle, n_space, n_space), dtype=float)
    scalar = np.tensordot(weights, angular, axes=(0, 0))
    angular /= float(np.sum(scalar) * dx**2)
    k_eff = 1.0
    outer_history = []
    total_inner = 0
    for outer in range(300):
        scalar_old = np.tensordot(weights, angular, axes=(0, 0))
        fission_source = NU_SIGMA_FISSION * indicator * scalar_old
        trial = angular.copy()
        for inner in range(1000):
            scalar_trial = np.tensordot(weights, trial, axes=(0, 0))
            isotropic_rhs = (SIGMA_SCATTER * scalar_trial + fission_source) / (2.0 * np.pi)
            updated = np.stack(
                [solver(isotropic_rhs.ravel()).reshape((n_space, n_space)) for solver in solvers]
            )
            change = relative_l2(updated, trial)
            trial = updated
            if change < inner_tolerance:
                break
        total_inner += inner + 1
        scalar_trial = np.tensordot(weights, trial, axes=(0, 0))
        norm = float(np.sum(scalar_trial) * dx**2)
        k_new = norm
        angular_new = trial / norm
        vector_change = relative_l2(angular_new, angular)
        outer_history.append((outer + 1, k_new, vector_change, inner + 1))
        angular = angular_new
        if abs(k_new - k_eff) < outer_tolerance and vector_change < 5.0 * outer_tolerance:
            k_eff = k_new
            break
        k_eff = k_new

    scalar = np.tensordot(weights, angular, axes=(0, 0))
    fission_source = NU_SIGMA_FISSION * indicator * scalar
    outgoing = np.full((4, n_angle, n_space), np.nan, dtype=np.float64)
    for angle, (mu, eta) in enumerate(directions):
        if mu < 0.0:
            outgoing[0, angle] = np.maximum(1.5 * angular[angle, :, 0] - 0.5 * angular[angle, :, 1], 0.0)
        if mu > 0.0:
            outgoing[1, angle] = np.maximum(1.5 * angular[angle, :, -1] - 0.5 * angular[angle, :, -2], 0.0)
        if eta < 0.0:
            outgoing[2, angle] = np.maximum(1.5 * angular[angle, 0, :] - 0.5 * angular[angle, 1, :], 0.0)
        if eta > 0.0:
            outgoing[3, angle] = np.maximum(1.5 * angular[angle, -1, :] - 0.5 * angular[angle, -2, :], 0.0)
    return {
        "n_space": np.array(n_space),
        "n_angle": np.array(n_angle),
        "grid": grid,
        "directions": directions,
        "weights": weights,
        "indicator": indicator,
        "angular_flux": angular,
        "scalar_flux": scalar,
        "fission_source": fission_source,
        "outgoing": outgoing,
        "k_eff": np.array(k_eff),
        "outer_history": np.asarray(outer_history),
        "outer_iterations": np.array(len(outer_history)),
        "total_inner_iterations": np.array(total_inner),
    }


def _integrated_outgoing(solution: dict[str, np.ndarray | float]) -> np.ndarray:
    outgoing = np.asarray(solution["outgoing"])
    directions = np.asarray(solution["directions"])
    weights = np.asarray(solution["weights"])
    normals = np.array(((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)))
    result = np.zeros((4, outgoing.shape[-1]))
    for side, normal in enumerate(normals):
        cosine = directions @ normal
        mask = cosine > 0.0
        result[side] = np.nansum(
            outgoing[side, mask] * (weights[mask] * cosine[mask])[:, None], axis=0
        )
    return result


def generate_reference() -> dict[str, float]:
    ensure_dirs()
    configurations = ((25, 8), (33, 12), (41, 16))
    solutions = {configuration: solve(*configuration) for configuration in configurations}
    finest = solutions[configurations[-1]]
    fine_grid = np.asarray(finest["grid"])
    fine_scalar = np.asarray(finest["scalar_flux"])
    fine_leakage = _integrated_outgoing(finest)
    convergence: dict[str, float | str | list[list[int]]] = {
        "method": "cell-centred S_N transport sweeps, converged scattering iteration, power iteration",
        "configurations": [list(item) for item in configurations],
        "k_eff_finest": float(finest["k_eff"]),
    }
    yy, xx = np.meshgrid(fine_grid, fine_grid, indexing="ij")
    for configuration in configurations[:-1]:
        coarse = solutions[configuration]
        interpolator = RegularGridInterpolator(
            (np.asarray(coarse["grid"]), np.asarray(coarse["grid"])),
            np.asarray(coarse["scalar_flux"]),
            bounds_error=False,
            fill_value=None,
        )
        coarse_scalar = interpolator(np.stack((yy.ravel(), xx.ravel()), axis=1)).reshape(fine_scalar.shape)
        label = f"{configuration[0]}x{configuration[1]}_to_41x16"
        convergence[f"scalar_{label}"] = relative_l2(coarse_scalar, fine_scalar)
        coarse_leakage = _integrated_outgoing(coarse)
        leakage_on_fine = np.stack(
            [np.interp(fine_grid, np.asarray(coarse["grid"]), coarse_leakage[side]) for side in range(4)]
        )
        convergence[f"leakage_{label}"] = relative_l2(leakage_on_fine, fine_leakage)
        convergence[f"k_eff_abs_{label}"] = abs(float(coarse["k_eff"]) - float(finest["k_eff"]))

    np.savez_compressed(RESULTS / "criticality_reference.npz", **finest)
    save_json(RESULTS / "criticality_reference_convergence.json", convergence)
    return {key: value for key, value in convergence.items() if isinstance(value, float)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-space", type=int)
    parser.add_argument("--n-angle", type=int)
    args = parser.parse_args()
    if args.n_space and args.n_angle:
        ensure_dirs()
        result = solve(args.n_space, args.n_angle)
        np.savez_compressed(RESULTS / f"criticality_reference_{args.n_space}_{args.n_angle}.npz", **result)
        print(float(result["k_eff"]))
    else:
        print(generate_reference())


if __name__ == "__main__":
    main()

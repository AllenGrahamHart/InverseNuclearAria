"""Experiment II: recovery of an internal source in neutron diffusion."""

from __future__ import annotations

import argparse
import math

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import spsolve
from torch import nn

from .common import (
    ACCENT_COLOR,
    CHECKPOINTS,
    DATA_COLOR,
    REC_COLOR,
    RESULTS,
    TRUTH_COLOR,
    MLP,
    RunMetadata,
    Timer,
    configure_plotting,
    ensure_dirs,
    radial_series_np,
    radial_series_torch,
    relative_l2,
    save_figure,
    save_json,
    set_seed,
    smooth_indicator_np,
    smooth_indicator_torch,
    star_level_np,
    star_level_torch,
)


DIFFUSION = 0.15
ABSORPTION = 0.80
TRUE_INTENSITY = 5.00
INTERFACE_WIDTH = 0.035
K_MODEL = 4
TRUE_A0 = 0.44
TRUE_COS = np.array([0.075, 0.035, 0.0, -0.018])
TRUE_SIN = np.array([-0.025, 0.0, 0.030, 0.0])


def source_np(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    level = star_level_np(x, y, TRUE_A0, TRUE_COS, TRUE_SIN)
    return TRUE_INTENSITY * smooth_indicator_np(level, INTERFACE_WIDTH)


def solve_reference(n: int) -> dict[str, np.ndarray | float]:
    """Second-order finite-difference reference with homogeneous extrapolated boundary."""
    grid = np.linspace(-1.0, 1.0, n)
    h = float(grid[1] - grid[0])
    interior = grid[1:-1]
    ni = n - 2
    one = np.ones(ni)
    laplace_1d = diags((one[:-1], -2.0 * one, one[:-1]), (-1, 0, 1)) / h**2
    laplace = kron(eye(ni), laplace_1d) + kron(laplace_1d, eye(ni))
    operator = -DIFFUSION * laplace + ABSORPTION * eye(ni * ni)
    xx_i, yy_i = np.meshgrid(interior, interior)
    rhs = source_np(xx_i, yy_i).ravel()
    solution = np.zeros((n, n), dtype=float)
    solution[1:-1, 1:-1] = spsolve(operator.tocsr(), rhs).reshape((ni, ni))

    # Positive outward neutron current J.n=-m grad(u).n, second-order one-sided.
    leakage = np.stack(
        (
            DIFFUSION * (4.0 * solution[1:-1, 1] - solution[1:-1, 2]) / (2.0 * h),
            DIFFUSION * (4.0 * solution[1:-1, -2] - solution[1:-1, -3]) / (2.0 * h),
            DIFFUSION * (4.0 * solution[1, 1:-1] - solution[2, 1:-1]) / (2.0 * h),
            DIFFUSION * (4.0 * solution[-2, 1:-1] - solution[-3, 1:-1]) / (2.0 * h),
        ),
        axis=0,
    )
    xx, yy = np.meshgrid(grid, grid)
    return {
        "n": float(n),
        "grid": grid,
        "field": solution,
        "source": source_np(xx, yy),
        "boundary_coordinate": interior,
        "leakage": leakage,
    }


def generate_reference() -> dict[str, float]:
    ensure_dirs()
    levels = (81, 121, 161)
    solutions = {n: solve_reference(n) for n in levels}
    finest = solutions[levels[-1]]
    fine_grid = np.asarray(finest["grid"])
    fine_field = np.asarray(finest["field"])
    fine_leakage = np.asarray(finest["leakage"])
    convergence: dict[str, float] = {}
    for n in levels[:-1]:
        coarse = solutions[n]
        interpolator = RegularGridInterpolator(
            (np.asarray(coarse["grid"]), np.asarray(coarse["grid"])),
            np.asarray(coarse["field"]),
        )
        yy, xx = np.meshgrid(fine_grid, fine_grid, indexing="ij")
        coarse_on_fine = interpolator(np.stack((yy.ravel(), xx.ravel()), axis=1)).reshape(fine_field.shape)
        convergence[f"field_n{n}_to_n{levels[-1]}"] = relative_l2(coarse_on_fine, fine_field)
        s_coarse = np.asarray(coarse["boundary_coordinate"])
        s_fine = np.asarray(finest["boundary_coordinate"])
        leakage_interp = np.stack(
            [np.interp(s_fine, s_coarse, side) for side in np.asarray(coarse["leakage"])]
        )
        convergence[f"leakage_n{n}_to_n{levels[-1]}"] = relative_l2(leakage_interp, fine_leakage)
    np.savez_compressed(RESULTS / "diffusion_reference.npz", **finest)
    save_json(
        RESULTS / "diffusion_reference_convergence.json",
        {
            **convergence,
            "method": "second-order five-point finite differences",
            "levels": list(levels),
        },
    )
    return convergence


class DiffusionField(nn.Module):
    def __init__(self, scale: float = 1.0) -> None:
        super().__init__()
        self.scale = scale
        self.mlp = MLP(2, width=64, depth=4)

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        boundary_factor = (1.0 - xy[:, 0] ** 2) * (1.0 - xy[:, 1] ** 2)
        return self.scale * boundary_factor * torch.nn.functional.softplus(self.mlp(xy).squeeze(-1))


def _inverse_softplus(value: float) -> float:
    return math.log(math.expm1(value))


def _physical_parameters(
    raw_a0: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    raw_intensity: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    a0 = 0.18 + torch.nn.functional.softplus(raw_a0)
    intensity = torch.nn.functional.softplus(raw_intensity)
    return a0, cosine, sine, intensity


def _snapshot(
    iteration: int,
    raw_a0: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    raw_intensity: torch.Tensor,
) -> np.ndarray:
    a0, c, s, intensity = _physical_parameters(raw_a0, cosine, sine, raw_intensity)
    return np.concatenate(
        ([float(iteration), float(a0.detach().cpu()), float(intensity.detach().cpu())], c.detach().cpu().numpy(), s.detach().cpu().numpy())
    )


def _reference_interpolators(reference: np.lib.npyio.NpzFile):
    grid = reference["grid"]
    field_interpolator = RegularGridInterpolator((grid, grid), reference["field"])
    boundary_coordinate = reference["boundary_coordinate"]

    def leakage(side: np.ndarray, coordinate: np.ndarray) -> np.ndarray:
        result = np.empty_like(coordinate, dtype=float)
        for index in range(4):
            mask = side == index
            result[mask] = np.interp(
                coordinate[mask], boundary_coordinate, reference["leakage"][index]
            )
        return result

    return field_interpolator, leakage


def train(
    seed: int = 0,
    iterations: int = 3000,
    device: str = "cpu",
    make_figures: bool = True,
    verbose: bool = True,
) -> dict[str, float]:
    ensure_dirs()
    if not (RESULTS / "diffusion_reference.npz").exists():
        generate_reference()
    reference = np.load(RESULTS / "diffusion_reference.npz")
    field_interpolator, leakage_interpolator = _reference_interpolators(reference)
    configure_plotting()
    set_seed(seed)
    torch.set_default_dtype(torch.float64)
    dtype = torch.float64
    dev = torch.device(device)

    model = DiffusionField(scale=float(reference["field"].max()) * 1.4).to(dev)
    raw_a0 = nn.Parameter(torch.tensor(_inverse_softplus(0.34 - 0.18), device=dev, dtype=dtype))
    cosine = nn.Parameter(torch.zeros(K_MODEL, device=dev, dtype=dtype))
    sine = nn.Parameter(torch.zeros(K_MODEL, device=dev, dtype=dtype))
    raw_intensity = nn.Parameter(torch.tensor(_inverse_softplus(3.5), device=dev, dtype=dtype))
    optimiser = torch.optim.Adam(
        [
            {"params": model.parameters(), "lr": 1.5e-3},
            {"params": [raw_a0, cosine, sine, raw_intensity], "lr": 8.0e-3},
        ]
    )

    # Fixed dense leakage observations, indexed consistently around the square.
    n_side = 80
    s_np = np.linspace(-0.975, 0.975, n_side)
    sides_np = np.repeat(np.arange(4), n_side)
    coordinates_np = np.tile(s_np, 4)
    points_np = np.empty((4 * n_side, 2))
    normals_np = np.empty_like(points_np)
    points_np[sides_np == 0] = np.stack((-np.ones(n_side), s_np), axis=1)
    normals_np[sides_np == 0] = np.array([-1.0, 0.0])
    points_np[sides_np == 1] = np.stack((np.ones(n_side), s_np), axis=1)
    normals_np[sides_np == 1] = np.array([1.0, 0.0])
    points_np[sides_np == 2] = np.stack((s_np, -np.ones(n_side)), axis=1)
    normals_np[sides_np == 2] = np.array([0.0, -1.0])
    points_np[sides_np == 3] = np.stack((s_np, np.ones(n_side)), axis=1)
    normals_np[sides_np == 3] = np.array([0.0, 1.0])
    leakage_np = leakage_interpolator(sides_np, coordinates_np)
    boundary_points = torch.as_tensor(points_np, device=dev, dtype=dtype).requires_grad_(True)
    boundary_normals = torch.as_tensor(normals_np, device=dev, dtype=dtype)
    leakage_data = torch.as_tensor(leakage_np, device=dev, dtype=dtype)
    leakage_scale = float(np.sqrt(np.mean(leakage_np**2)))

    # Sparse in-core flux monitors break the near-degeneracy between a large,
    # weak source and a small, strong source that have similar total leakage.
    sensor_axis = np.linspace(-0.72, 0.72, 7)
    sensor_x, sensor_y = np.meshgrid(sensor_axis, sensor_axis)
    sensor_points_np = np.stack((sensor_x.ravel(), sensor_y.ravel()), axis=1)
    sensor_values_np = field_interpolator(sensor_points_np[:, [1, 0]])
    sensor_points = torch.as_tensor(sensor_points_np, device=dev, dtype=dtype)
    sensor_values = torch.as_tensor(sensor_values_np, device=dev, dtype=dtype)
    sensor_scale = float(np.sqrt(np.mean(sensor_values_np**2)))

    validation_axis = np.linspace(-0.98, 0.98, 65)
    xv, yv = np.meshgrid(validation_axis, validation_axis)
    validation_points_np = np.stack((xv.ravel(), yv.ravel()), axis=1)
    # RegularGridInterpolator expects (y,x) because the field array is row-major in y.
    validation_truth = field_interpolator(validation_points_np[:, [1, 0]])
    validation_points = torch.as_tensor(validation_points_np, device=dev, dtype=dtype)
    theta_eval = np.linspace(0.0, 2.0 * np.pi, 1000, endpoint=False)
    true_radius, _ = radial_series_np(theta_eval, TRUE_A0, TRUE_COS, TRUE_SIN)

    history = {name: [] for name in ("total", "pde", "leakage", "sensor", "regularisation", "geometry", "intensity_error", "field")}
    snapshots: list[np.ndarray] = [_snapshot(0, raw_a0, cosine, sine, raw_intensity)]
    snapshot_iterations = set(
        np.unique(np.round(np.linspace(0, iterations, 7)).astype(int)).tolist()
    )

    with Timer() as timer:
        for iteration in range(1, iterations + 1):
            optimiser.zero_grad(set_to_none=True)
            interior = (2.0 * torch.rand((1200, 2), device=dev, dtype=dtype) - 1.0).requires_grad_(True)
            field = model(interior)
            gradient = torch.autograd.grad(field.sum(), interior, create_graph=True)[0]
            laplacian = sum(
                torch.autograd.grad(gradient[:, d].sum(), interior, create_graph=True)[0][:, d]
                for d in range(2)
            )
            a0, c, s, intensity = _physical_parameters(raw_a0, cosine, sine, raw_intensity)
            level = star_level_torch(interior[:, 0], interior[:, 1], a0, c, s)
            source = intensity * smooth_indicator_torch(level, INTERFACE_WIDTH)
            residual = -DIFFUSION * laplacian + ABSORPTION * field - source
            pde_loss = torch.mean(residual**2) / TRUE_INTENSITY**2

            boundary_field = model(boundary_points)
            boundary_gradient = torch.autograd.grad(
                boundary_field.sum(), boundary_points, create_graph=True
            )[0]
            leakage_prediction = -DIFFUSION * torch.sum(boundary_gradient * boundary_normals, dim=1)
            leakage_loss = torch.mean((leakage_prediction - leakage_data) ** 2) / leakage_scale**2
            sensor_prediction = model(sensor_points)
            sensor_loss = torch.mean((sensor_prediction - sensor_values) ** 2) / sensor_scale**2

            k = torch.arange(1, K_MODEL + 1, device=dev, dtype=dtype)
            spectral = torch.sum(k**4 * (c**2 + s**2))
            theta_penalty = torch.linspace(0.0, 2.0 * math.pi, 256, device=dev, dtype=dtype)
            radius_penalty, _ = radial_series_torch(theta_penalty, a0, c, s)
            positivity = torch.mean(torch.relu(0.18 - radius_penalty) ** 2)
            regularisation = 1.0e-4 * spectral + 20.0 * positivity
            total = pde_loss + 4.0 * leakage_loss + 8.0 * sensor_loss + regularisation
            total.backward()
            optimiser.step()

            history["total"].append(float(total.detach().cpu()))
            history["pde"].append(float(pde_loss.detach().cpu()))
            history["leakage"].append(float(leakage_loss.detach().cpu()))
            history["sensor"].append(float(sensor_loss.detach().cpu()))
            history["regularisation"].append(float(regularisation.detach().cpu()))
            if iteration == 1 or iteration % 50 == 0 or iteration == iterations:
                with torch.no_grad():
                    prediction = model(validation_points).cpu().numpy()
                    a0_np = float(a0.detach().cpu())
                    c_np, s_np_fit = c.detach().cpu().numpy(), s.detach().cpu().numpy()
                    learned_radius, _ = radial_series_np(theta_eval, a0_np, c_np, s_np_fit)
                history["geometry"].append(float(np.sqrt(np.mean((learned_radius - true_radius) ** 2))))
                history["intensity_error"].append(abs(float(intensity.detach().cpu()) - TRUE_INTENSITY) / TRUE_INTENSITY)
                history["field"].append(relative_l2(prediction, validation_truth))
            else:
                history["geometry"].append(np.nan)
                history["intensity_error"].append(np.nan)
                history["field"].append(np.nan)
            if iteration in snapshot_iterations:
                snapshots.append(_snapshot(iteration, raw_a0, cosine, sine, raw_intensity))
            if verbose and (iteration == 1 or iteration % max(1, iterations // 10) == 0):
                print(
                    f"diffusion seed={seed} it={iteration:5d} total={float(total):.3e} "
                    f"a0={float(a0):.4f} s0={float(intensity):.4f}"
                )

    a0, c, s, intensity = _physical_parameters(raw_a0, cosine, sine, raw_intensity)
    with torch.no_grad():
        validation_prediction = model(validation_points).cpu().numpy()
    boundary_field = model(boundary_points)
    boundary_gradient = torch.autograd.grad(boundary_field.sum(), boundary_points)[0]
    leakage_prediction = (-DIFFUSION * torch.sum(boundary_gradient * boundary_normals, dim=1)).detach().cpu().numpy()
    with torch.no_grad():
        sensor_prediction_np = model(sensor_points).cpu().numpy()
    learned_radius, _ = radial_series_np(
        theta_eval,
        float(a0.detach().cpu()),
        c.detach().cpu().numpy(),
        s.detach().cpu().numpy(),
    )
    metrics = {
        "geometry_rms": float(np.sqrt(np.mean((learned_radius - true_radius) ** 2))),
        "field_relative_l2": relative_l2(validation_prediction, validation_truth),
        "leakage_relative_l2": relative_l2(leakage_prediction, leakage_np),
        "sensor_relative_l2": relative_l2(sensor_prediction_np, sensor_values_np),
        "intensity_true": TRUE_INTENSITY,
        "intensity_recovered": float(intensity.detach().cpu()),
        "intensity_relative_error": abs(float(intensity.detach().cpu()) - TRUE_INTENSITY) / TRUE_INTENSITY,
        **RunMetadata(
            case="diffusion",
            seed=seed,
            iterations=iterations,
            runtime_seconds=timer.elapsed,
            device=str(dev),
            dtype=str(dtype),
        ).as_dict(),
    }
    stem = f"diffusion_seed{seed}"
    np.savez_compressed(
        RESULTS / f"{stem}.npz",
        **{key: np.asarray(value) for key, value in history.items()},
        snapshots=np.stack(snapshots),
        validation_axis=validation_axis,
        validation_truth=validation_truth.reshape(xv.shape),
        validation_pred=validation_prediction.reshape(xv.shape),
        boundary_points=points_np,
        boundary_sides=sides_np,
        boundary_coordinate=coordinates_np,
        leakage_true=leakage_np,
        leakage_pred=leakage_prediction,
        sensor_points=sensor_points_np,
        sensor_true=sensor_values_np,
        sensor_pred=sensor_prediction_np,
        a0=np.array(float(a0.detach().cpu())),
        cosine=c.detach().cpu().numpy(),
        sine=s.detach().cpu().numpy(),
        intensity=np.array(float(intensity.detach().cpu())),
    )
    torch.save(
        {
            "model": model.state_dict(),
            "scale": model.scale,
            "a0": a0.detach().cpu(),
            "cosine": c.detach().cpu(),
            "sine": s.detach().cpu(),
            "intensity": intensity.detach().cpu(),
        },
        CHECKPOINTS / f"{stem}.pt",
    )
    save_json(RESULTS / f"{stem}.json", metrics)
    if make_figures:
        plot(seed)
    return metrics


def _snapshot_radius(theta: np.ndarray, snapshot: np.ndarray) -> np.ndarray:
    return radial_series_np(theta, snapshot[1], snapshot[3:7], snapshot[7:11])[0]


def plot(seed: int = 0) -> None:
    configure_plotting()
    data = np.load(RESULTS / f"diffusion_seed{seed}.npz")
    axis = data["validation_axis"]
    xx, yy = np.meshgrid(axis, axis)
    truth, prediction = data["validation_truth"], data["validation_pred"]
    error = np.abs(prediction - truth)
    theta = np.linspace(0.0, 2.0 * np.pi, 800, endpoint=False)
    true_radius, _ = radial_series_np(theta, TRUE_A0, TRUE_COS, TRUE_SIN)
    learned_radius, _ = radial_series_np(theta, float(data["a0"]), data["cosine"], data["sine"])

    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.4), constrained_layout=True)
    colours = plt.cm.viridis(np.linspace(0.15, 0.9, len(data["snapshots"])))
    for colour, snapshot in zip(colours, data["snapshots"]):
        radius = _snapshot_radius(theta, snapshot)
        axes[0, 0].plot(radius * np.cos(theta), radius * np.sin(theta), color=colour, label=f"{int(snapshot[0])}")
    axes[0, 0].plot(true_radius * np.cos(theta), true_radius * np.sin(theta), "--", color=TRUTH_COLOR, lw=2.0, label="truth")
    axes[0, 0].set_xlim(-1, 1); axes[0, 0].set_ylim(-1, 1); axes[0, 0].set_aspect("equal")
    axes[0, 0].set_title("(a) Source boundary during optimisation")
    axes[0, 0].legend(title="iteration", ncol=2, fontsize=6.5, title_fontsize=7)

    source_true = TRUE_INTENSITY * smooth_indicator_np(star_level_np(xx, yy, TRUE_A0, TRUE_COS, TRUE_SIN), INTERFACE_WIDTH)
    source_pred = float(data["intensity"]) * smooth_indicator_np(star_level_np(xx, yy, float(data["a0"]), data["cosine"], data["sine"]), INTERFACE_WIDTH)
    source_vmax = max(float(source_true.max()), float(source_pred.max()))
    image = axes[0, 1].pcolormesh(xx, yy, source_true, shading="auto", cmap="plasma", vmin=0.0, vmax=source_vmax)
    axes[0, 1].set_aspect("equal"); axes[0, 1].set_title(r"(b) True source $q^\star$")
    fig.colorbar(image, ax=axes[0, 1], fraction=0.046)
    image = axes[0, 2].pcolormesh(xx, yy, source_pred, shading="auto", cmap="plasma", vmin=0.0, vmax=source_vmax)
    axes[0, 2].contour(xx, yy, source_true, levels=[TRUE_INTENSITY / 2], colors=[TRUTH_COLOR], linestyles="--")
    axes[0, 2].set_aspect("equal"); axes[0, 2].set_title(r"(c) Reconstructed source $\widehat q$")
    fig.colorbar(image, ax=axes[0, 2], fraction=0.046)

    vmin, vmax = float(truth.min()), float(truth.max())
    for plot_axis, field, title in (
        (axes[1, 0], truth, r"(d) Reference $u^\star$"),
        (axes[1, 1], prediction, r"(e) Neural $u_w$"),
    ):
        image = plot_axis.pcolormesh(xx, yy, field, shading="auto", cmap="viridis", vmin=vmin, vmax=vmax)
        plot_axis.set_aspect("equal"); plot_axis.set_title(title)
        fig.colorbar(image, ax=plot_axis, fraction=0.046)
    image = axes[1, 2].pcolormesh(xx, yy, error, shading="auto", cmap="magma")
    axes[1, 2].set_aspect("equal"); axes[1, 2].set_title(r"(f) $|u_w-u^\star|$")
    fig.colorbar(image, ax=axes[1, 2], fraction=0.046)
    save_figure(fig, "diffusion_geometry_state.pdf")

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.25), constrained_layout=True)
    for side, label in enumerate(("left", "right", "bottom", "top")):
        mask = data["boundary_sides"] == side
        order = np.argsort(data["boundary_coordinate"][mask])
        coordinate = data["boundary_coordinate"][mask][order]
        axes[0].plot(coordinate, data["leakage_true"][mask][order], label=label)
        axes[1].plot(coordinate, data["leakage_pred"][mask][order], label=label)
    axes[0].set_title(r"(a) Synthetic outward current $J_n^\star$")
    axes[1].set_title(r"(b) Reconstructed outward current $\widehat J_n$")
    for plot_axis in axes[:2]:
        plot_axis.set_xlabel("boundary coordinate")
        plot_axis.set_ylabel("current")
        plot_axis.legend(ncol=2)
    lower = min(float(data["sensor_true"].min()), float(data["sensor_pred"].min()))
    upper = max(float(data["sensor_true"].max()), float(data["sensor_pred"].max()))
    axes[2].scatter(data["sensor_true"], data["sensor_pred"], s=18, color=REC_COLOR, alpha=0.8)
    axes[2].plot((lower, upper), (lower, upper), "--", color=TRUTH_COLOR)
    axes[2].set_xlabel("reference flux")
    axes[2].set_ylabel("neural flux")
    axes[2].set_title("(c) In-core flux monitors")
    save_figure(fig, "diffusion_observations.pdf")

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.35), constrained_layout=True)
    for name, label, colour in (
        ("total", "total", TRUTH_COLOR),
        ("pde", "PDE", DATA_COLOR),
        ("leakage", "leakage", REC_COLOR),
        ("sensor", "in-core data", "#7B2CBF"),
        ("regularisation", "regularisation", ACCENT_COLOR),
    ):
        axes[0].semilogy(np.maximum(data[name], 1.0e-16), color=colour, label=label)
    axes[0].set_title("(a) Loss components"); axes[0].set_xlabel("iteration"); axes[0].set_ylabel("empirical loss"); axes[0].legend()
    index = np.flatnonzero(np.isfinite(data["geometry"]))
    axes[1].semilogy(index, data["geometry"][index], color=REC_COLOR, label="geometry RMS")
    axes[1].semilogy(index, data["field"][index], color=DATA_COLOR, label="field relative $L^2$")
    axes[1].semilogy(index, data["intensity_error"][index], color=ACCENT_COLOR, label="intensity relative error")
    axes[1].set_title("(b) Reconstruction errors"); axes[1].set_xlabel("iteration"); axes[1].set_ylabel("error"); axes[1].legend()
    snapshots = data["snapshots"]
    axes[2].plot(snapshots[:, 0], snapshots[:, 2], "o-", color=REC_COLOR, label=r"$\widehat s_0$")
    axes[2].axhline(TRUE_INTENSITY, color=TRUTH_COLOR, linestyle="--", label=r"$s_0^\star$")
    axes[2].set_title("(c) Source intensity"); axes[2].set_xlabel("iteration"); axes[2].set_ylabel(r"$s_0$"); axes[2].legend()
    save_figure(fig, "diffusion_diagnostics.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if args.reference_only:
        print(generate_reference())
    elif args.plot_only:
        plot(args.seed)
    else:
        print(train(args.seed, args.iterations, args.device, not args.no_figures, not args.quiet))


if __name__ == "__main__":
    main()

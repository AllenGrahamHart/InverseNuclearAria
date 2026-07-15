"""Experiment I: joint recovery of an elliptic field and its outer boundary."""

from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.path import Path as PolygonPath
from torch import nn

from .common import (
    ACCENT_COLOR,
    CHECKPOINTS,
    DATA_COLOR,
    FIGURES,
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
)


TRUE_A0 = 1.40
TRUE_COS = np.zeros(5)
TRUE_SIN = np.array([0.60, 0.30, 0.15, 0.0, 0.0])
K_MODEL = 5


def u_true_np(xy: np.ndarray) -> np.ndarray:
    x, y = xy[..., 0], xy[..., 1]
    return x * x + x * y + 2.0 * y * y


def grad_u_true_np(xy: np.ndarray) -> np.ndarray:
    x, y = xy[..., 0], xy[..., 1]
    return np.stack((2.0 * x + y, x + 4.0 * y), axis=-1)


def true_boundary(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return radial_series_np(theta, TRUE_A0, TRUE_COS, TRUE_SIN)


def true_cauchy(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    radius, derivative = true_boundary(theta)
    ct, st = np.cos(theta), np.sin(theta)
    points = np.stack((radius * ct, radius * st), axis=-1)
    normal = np.stack(
        (derivative * st + radius * ct, -derivative * ct + radius * st), axis=-1
    )
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    return points, u_true_np(points), np.sum(grad_u_true_np(points) * normal, axis=-1)


class ToyField(nn.Module):
    def __init__(self, length_scale: float, field_scale: float) -> None:
        super().__init__()
        self.length_scale = length_scale
        self.field_scale = field_scale
        self.mlp = MLP(2, width=64, depth=3)

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        return self.field_scale * self.mlp(xy / self.length_scale).squeeze(-1)


def _snapshot(
    iteration: int,
    a0: nn.Parameter,
    cosine: nn.Parameter,
    sine: nn.Parameter,
) -> np.ndarray:
    return np.concatenate(
        ([float(iteration), float(a0.detach().cpu())], cosine.detach().cpu().numpy(), sine.detach().cpu().numpy())
    )


def _evaluation_points(n_theta: int = 120, n_radial: int = 22) -> np.ndarray:
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    radius, _ = true_boundary(theta)
    fractions = np.sqrt(np.linspace(0.01, 0.99, n_radial))
    rr = radius[:, None] * fractions[None, :]
    return np.stack(
        (rr * np.cos(theta)[:, None], rr * np.sin(theta)[:, None]), axis=-1
    ).reshape(-1, 2)


def train(
    seed: int = 0,
    iterations: int = 5000,
    device: str = "cpu",
    make_figures: bool = True,
    verbose: bool = True,
) -> dict[str, float]:
    ensure_dirs()
    configure_plotting()
    set_seed(seed)
    torch.set_default_dtype(torch.float64)
    dev = torch.device(device)
    dtype = torch.float64

    n_interior, n_boundary = 800, 360
    theta_np = np.linspace(0.0, 2.0 * np.pi, n_boundary, endpoint=False)
    _, g_np, h_np = true_cauchy(theta_np)
    theta = torch.as_tensor(theta_np, device=dev, dtype=dtype)
    g_data = torch.as_tensor(g_np, device=dev, dtype=dtype)
    h_data = torch.as_tensor(h_np, device=dev, dtype=dtype)
    ct, st = torch.cos(theta), torch.sin(theta)

    dense_theta = np.linspace(0.0, 2.0 * np.pi, 2000, endpoint=False)
    true_radius, _ = true_boundary(dense_theta)
    length_scale = 1.2 * float(true_radius.max())
    field_scale = max(1.0, float(np.max(np.abs(g_np))))
    model = ToyField(length_scale, field_scale).to(dev)

    a0 = nn.Parameter(torch.tensor(1.0, device=dev, dtype=dtype))
    cosine = nn.Parameter(torch.zeros(K_MODEL, device=dev, dtype=dtype))
    sine = nn.Parameter(torch.zeros(K_MODEL, device=dev, dtype=dtype))
    optimiser = torch.optim.Adam(
        [
            {"params": model.parameters(), "lr": 2.0e-3},
            {"params": [a0, cosine, sine], "lr": 2.0e-2},
        ]
    )

    history = {name: [] for name in ("total", "pde", "dirichlet", "neumann", "geometry", "field")}
    snapshots: list[np.ndarray] = [_snapshot(0, a0, cosine, sine)]
    snapshot_iterations = set(
        np.unique(np.round(np.linspace(0, iterations, 7)).astype(int)).tolist()
    )
    evaluation_points = _evaluation_points()
    evaluation_tensor = torch.as_tensor(evaluation_points, device=dev, dtype=dtype)
    evaluation_truth = u_true_np(evaluation_points)
    best_loss = math.inf
    best_state: dict[str, object] | None = None

    with Timer() as timer:
        for iteration in range(1, iterations + 1):
            optimiser.zero_grad(set_to_none=True)

            theta_i = 2.0 * math.pi * torch.rand(n_interior, device=dev, dtype=dtype)
            area_fraction = torch.rand(n_interior, device=dev, dtype=dtype)
            with torch.no_grad():
                radius_i, _ = radial_series_torch(theta_i, a0, cosine, sine)
            rho = torch.sqrt(area_fraction) * radius_i
            interior = torch.stack(
                (rho * torch.cos(theta_i), rho * torch.sin(theta_i)), dim=1
            ).detach().requires_grad_(True)
            u = model(interior)
            gradient = torch.autograd.grad(u.sum(), interior, create_graph=True)[0]
            laplacian = sum(
                torch.autograd.grad(gradient[:, d].sum(), interior, create_graph=True)[0][:, d]
                for d in range(2)
            )
            pde_loss = torch.mean((laplacian - 6.0) ** 2)

            radius_b, derivative_b = radial_series_torch(theta, a0, cosine, sine)
            boundary = torch.stack((radius_b * ct, radius_b * st), dim=1)
            u_boundary = model(boundary)
            dirichlet_loss = torch.mean((u_boundary - g_data) ** 2)
            boundary_gradient = torch.autograd.grad(
                u_boundary.sum(), boundary, create_graph=True
            )[0]
            normal_x = derivative_b * st + radius_b * ct
            normal_y = -derivative_b * ct + radius_b * st
            norm = torch.sqrt(radius_b**2 + derivative_b**2 + 1.0e-14)
            flux = (boundary_gradient[:, 0] * normal_x + boundary_gradient[:, 1] * normal_y) / norm
            neumann_loss = torch.mean((flux - h_data) ** 2)
            positivity = torch.mean(torch.relu(0.20 - radius_b) ** 2)
            spectral = torch.sum(
                torch.arange(1, K_MODEL + 1, device=dev, dtype=dtype) ** 4
                * (cosine**2 + sine**2)
            )
            total = pde_loss + 2.0 * dirichlet_loss + 2.0 * neumann_loss + 20.0 * positivity + 1.0e-7 * spectral
            total.backward()
            optimiser.step()

            # Retain the best empirical-risk iterate.  Late Adam steps can
            # occasionally leave an otherwise well-converged Cauchy fit; using
            # the minimum-loss iterate is the deterministic analogue of early
            # stopping and is applied before any test metrics are evaluated.
            total_value = float(total.detach().cpu())
            if total_value < best_loss:
                best_loss = total_value
                best_state = {
                    "model": copy.deepcopy(model.state_dict()),
                    "a0": a0.detach().clone(),
                    "cosine": cosine.detach().clone(),
                    "sine": sine.detach().clone(),
                    "iteration": iteration,
                }

            history["total"].append(total_value)
            history["pde"].append(float(pde_loss.detach().cpu()))
            history["dirichlet"].append(float(dirichlet_loss.detach().cpu()))
            history["neumann"].append(float(neumann_loss.detach().cpu()))

            if iteration == 1 or iteration % 50 == 0 or iteration == iterations:
                with torch.no_grad():
                    learned_eval = model(evaluation_tensor).detach().cpu().numpy()
                    learned_radius, _ = radial_series_np(
                        dense_theta,
                        float(a0.detach().cpu()),
                        cosine.detach().cpu().numpy(),
                        sine.detach().cpu().numpy(),
                    )
                history["geometry"].append(float(np.sqrt(np.mean((learned_radius - true_radius) ** 2))))
                history["field"].append(relative_l2(learned_eval, evaluation_truth))
            else:
                history["geometry"].append(np.nan)
                history["field"].append(np.nan)

            if iteration in snapshot_iterations:
                snapshots.append(_snapshot(iteration, a0, cosine, sine))
            if verbose and (iteration == 1 or iteration % max(1, iterations // 10) == 0):
                print(
                    f"toy seed={seed} it={iteration:5d} total={float(total):.3e} "
                    f"pde={float(pde_loss):.3e} a0={float(a0):.4f}"
                )

    if best_state is None:
        raise RuntimeError("No optimisation iterate was recorded")
    model.load_state_dict(best_state["model"])
    with torch.no_grad():
        a0.copy_(best_state["a0"])
        cosine.copy_(best_state["cosine"])
        sine.copy_(best_state["sine"])

    with torch.no_grad():
        final_radius, _ = radial_series_np(
            dense_theta,
            float(a0.detach().cpu()),
            cosine.detach().cpu().numpy(),
            sine.detach().cpu().numpy(),
        )
        final_field = model(evaluation_tensor).detach().cpu().numpy()
    radius_error = float(np.sqrt(np.mean((final_radius - true_radius) ** 2)))
    field_error = relative_l2(final_field, evaluation_truth)

    radius_b, derivative_b = radial_series_torch(theta, a0, cosine, sine)
    boundary = torch.stack((radius_b * ct, radius_b * st), dim=1).requires_grad_(True)
    u_boundary = model(boundary)
    boundary_gradient = torch.autograd.grad(u_boundary.sum(), boundary)[0]
    flux = (
        boundary_gradient[:, 0] * (derivative_b * st + radius_b * ct)
        + boundary_gradient[:, 1] * (-derivative_b * ct + radius_b * st)
    ) / torch.sqrt(radius_b**2 + derivative_b**2 + 1.0e-14)
    predicted_g = u_boundary.detach().cpu().numpy()
    predicted_h = flux.detach().cpu().numpy()
    dirichlet_error = relative_l2(predicted_g, g_np)
    neumann_error = relative_l2(predicted_h, h_np)

    stem = f"toy_seed{seed}"
    history_np = {key: np.asarray(value) for key, value in history.items()}
    np.savez_compressed(
        RESULTS / f"{stem}.npz",
        **history_np,
        snapshots=np.stack(snapshots),
        theta_boundary=theta_np,
        g_true=g_np,
        h_true=h_np,
        g_pred=predicted_g,
        h_pred=predicted_h,
        a0=np.array(float(a0.detach().cpu())),
        cosine=cosine.detach().cpu().numpy(),
        sine=sine.detach().cpu().numpy(),
        evaluation_points=evaluation_points,
        evaluation_true=evaluation_truth,
        evaluation_pred=final_field,
        selected_iteration=np.array(int(best_state["iteration"])),
    )
    torch.save(
        {
            "model": model.state_dict(),
            "a0": a0.detach().cpu(),
            "cosine": cosine.detach().cpu(),
            "sine": sine.detach().cpu(),
            "length_scale": length_scale,
            "field_scale": field_scale,
        },
        CHECKPOINTS / f"{stem}.pt",
    )
    metrics = {
        "boundary_rms": radius_error,
        "field_relative_l2": field_error,
        "dirichlet_relative_l2": dirichlet_error,
        "neumann_relative_l2": neumann_error,
        "a0_true": TRUE_A0,
        "a0_recovered": float(a0.detach().cpu()),
        "a0_relative_error": abs(float(a0.detach().cpu()) - TRUE_A0) / TRUE_A0,
        **RunMetadata(
            case="toy",
            seed=seed,
            iterations=iterations,
            runtime_seconds=timer.elapsed,
            device=str(dev),
            dtype=str(dtype),
        ).as_dict(),
    }
    save_json(RESULTS / f"{stem}.json", metrics)
    if make_figures:
        plot(seed)
    return metrics


def _snapshot_radius(theta: np.ndarray, snapshot: np.ndarray) -> np.ndarray:
    return radial_series_np(theta, snapshot[1], snapshot[2:7], snapshot[7:12])[0]


def plot(seed: int = 0) -> None:
    configure_plotting()
    ensure_dirs()
    data = np.load(RESULTS / f"toy_seed{seed}.npz")
    checkpoint = torch.load(CHECKPOINTS / f"toy_seed{seed}.pt", map_location="cpu", weights_only=False)
    torch.set_default_dtype(torch.float64)
    model = ToyField(checkpoint["length_scale"], checkpoint["field_scale"])
    model.load_state_dict(checkpoint["model"])
    model.eval()

    theta = np.linspace(0.0, 2.0 * np.pi, 800, endpoint=False)
    true_radius, _ = true_boundary(theta)
    learned_radius, _ = radial_series_np(theta, float(data["a0"]), data["cosine"], data["sine"])

    grid = np.linspace(-2.25, 2.25, 230)
    xx, yy = np.meshgrid(grid, grid)
    points = np.stack((xx.ravel(), yy.ravel()), axis=1)
    polygon = np.stack((true_radius * np.cos(theta), true_radius * np.sin(theta)), axis=1)
    inside = PolygonPath(polygon).contains_points(points).reshape(xx.shape)
    truth = u_true_np(np.stack((xx, yy), axis=-1))
    with torch.no_grad():
        prediction = model(torch.as_tensor(points, dtype=torch.float64)).numpy().reshape(xx.shape)
    truth = np.where(inside, truth, np.nan)
    prediction = np.where(inside, prediction, np.nan)
    error = np.abs(prediction - truth)

    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.5), constrained_layout=True)
    snapshots = data["snapshots"]
    colours = plt.cm.viridis(np.linspace(0.15, 0.9, len(snapshots)))
    for colour, snapshot in zip(colours, snapshots):
        radius = _snapshot_radius(theta, snapshot)
        axes[0, 0].plot(radius * np.cos(theta), radius * np.sin(theta), color=colour, label=f"{int(snapshot[0])}")
    axes[0, 0].plot(polygon[:, 0], polygon[:, 1], "--", color=TRUTH_COLOR, lw=2.0, label="truth")
    axes[0, 0].set_title("(a) Geometry during optimisation")
    axes[0, 0].legend(title="iteration", ncol=2, fontsize=6.7, title_fontsize=7)
    axes[0, 0].set_aspect("equal")

    axes[0, 1].plot(polygon[:, 0], polygon[:, 1], "--", color=TRUTH_COLOR, lw=2.0, label="truth")
    axes[0, 1].plot(learned_radius * np.cos(theta), learned_radius * np.sin(theta), color=REC_COLOR, label="reconstruction")
    axes[0, 1].set_title("(b) Final geometry")
    axes[0, 1].set_aspect("equal")
    axes[0, 1].legend()

    radius_error = learned_radius - true_radius
    axes[0, 2].plot(theta, radius_error, color=REC_COLOR)
    axes[0, 2].axhline(0.0, color=TRUTH_COLOR, lw=0.8)
    axes[0, 2].set_xlabel(r"$\theta$")
    axes[0, 2].set_ylabel(r"$\widehat r-r^\star$")
    axes[0, 2].set_title("(c) Radial error")

    vmin, vmax = float(np.nanmin(truth)), float(np.nanmax(truth))
    for axis, field, title in (
        (axes[1, 0], truth, r"(d) Exact $u^\star$"),
        (axes[1, 1], prediction, r"(e) Neural $u_{w}$"),
    ):
        image = axis.pcolormesh(xx, yy, field, shading="auto", cmap="viridis", vmin=vmin, vmax=vmax)
        axis.plot(polygon[:, 0], polygon[:, 1], "--", color="white", lw=0.8)
        axis.set_aspect("equal")
        axis.set_title(title)
        fig.colorbar(image, ax=axis, fraction=0.046)
    image = axes[1, 2].pcolormesh(xx, yy, error, shading="auto", cmap="magma")
    axes[1, 2].plot(polygon[:, 0], polygon[:, 1], "--", color="white", lw=0.8)
    axes[1, 2].set_aspect("equal")
    axes[1, 2].set_title(r"(f) $|u_w-u^\star|$")
    fig.colorbar(image, ax=axes[1, 2], fraction=0.046)
    save_figure(fig, "toy_geometry_state.pdf")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.25), constrained_layout=True)
    boundary_angle = data["theta_boundary"]
    axes[0].plot(boundary_angle, data["g_true"], color=TRUTH_COLOR, label="synthetic data")
    axes[0].plot(boundary_angle, data["g_pred"], "--", color=REC_COLOR, label="reconstruction")
    axes[0].set_title(r"(a) Dirichlet trace $g$")
    axes[0].set_xlabel(r"$\theta$")
    axes[0].legend()
    axes[1].plot(boundary_angle, data["h_true"], color=TRUTH_COLOR, label="synthetic data")
    axes[1].plot(boundary_angle, data["h_pred"], "--", color=REC_COLOR, label="reconstruction")
    axes[1].set_title(r"(b) Normal flux $h$")
    axes[1].set_xlabel(r"$\theta$")
    axes[1].legend()
    save_figure(fig, "toy_observations.pdf")

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.35), constrained_layout=True)
    for name, label, colour in (
        ("total", "total", TRUTH_COLOR),
        ("pde", "PDE", DATA_COLOR),
        ("dirichlet", "Dirichlet", ACCENT_COLOR),
        ("neumann", "Neumann", REC_COLOR),
    ):
        axes[0].semilogy(np.maximum(data[name], 1.0e-16), label=label, color=colour, alpha=0.9)
    axes[0].set_xlabel("iteration")
    axes[0].set_ylabel("empirical loss")
    axes[0].set_title("(a) Loss components")
    axes[0].legend()

    metric_index = np.flatnonzero(np.isfinite(data["geometry"]))
    axes[1].semilogy(metric_index, data["geometry"][metric_index], color=REC_COLOR, label="boundary RMS")
    axes[1].semilogy(metric_index, data["field"][metric_index], color=DATA_COLOR, label="field relative $L^2$")
    axes[1].set_xlabel("iteration")
    axes[1].set_ylabel("error")
    axes[1].set_title("(b) Reconstruction errors")
    axes[1].legend()

    labels = [r"$a_0$"] + [rf"$c_{k}$" for k in range(1, 6)] + [rf"$s_{k}$" for k in range(1, 6)]
    truth_coeff = np.concatenate(([TRUE_A0], TRUE_COS, TRUE_SIN))
    learned_coeff = np.concatenate(([float(data["a0"])], data["cosine"], data["sine"]))
    positions = np.arange(len(labels))
    axes[2].bar(positions - 0.19, truth_coeff, 0.38, color=TRUTH_COLOR, label="truth")
    axes[2].bar(positions + 0.19, learned_coeff, 0.38, color=REC_COLOR, label="reconstruction")
    axes[2].set_xticks(positions, labels, rotation=45)
    axes[2].set_title("(c) Geometry coefficients")
    axes[2].legend()
    save_figure(fig, "toy_diagnostics.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.plot_only:
        plot(args.seed)
    else:
        metrics = train(
            seed=args.seed,
            iterations=args.iterations,
            device=args.device,
            make_figures=not args.no_figures,
            verbose=not args.quiet,
        )
        print(metrics)


if __name__ == "__main__":
    main()

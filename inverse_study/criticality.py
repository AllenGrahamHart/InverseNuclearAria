"""Experiment IV: inverse fissile geometry and eigenvalue in planar transport."""

from __future__ import annotations

import argparse
import math

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator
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
    device_from_arg,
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
from .criticality_reference import (
    INTERFACE_WIDTH,
    NU_SIGMA_FISSION,
    SIGMA_SCATTER,
    SIGMA_TOTAL,
    TRUE_A0,
    TRUE_COS,
    TRUE_SIN,
    generate_reference,
)


K_MODEL = 4


class CriticalityField(nn.Module):
    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = scale
        self.mlp = MLP(4, width=72, depth=4)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.scale * torch.nn.functional.softplus(self.mlp(features).squeeze(-1))


def _inverse_softplus(value: float) -> float:
    return math.log(math.expm1(value))


def _physical_parameters(raw_a0, cosine, sine, raw_k):
    return (
        0.20 + torch.nn.functional.softplus(raw_a0),
        cosine,
        sine,
        0.20 + torch.nn.functional.softplus(raw_k),
    )


def _snapshot(iteration, raw_a0, cosine, sine, raw_k) -> np.ndarray:
    a0, c, s, k_eff = _physical_parameters(raw_a0, cosine, sine, raw_k)
    return np.concatenate(
        ([float(iteration), float(a0.detach().cpu()), float(k_eff.detach().cpu())], c.detach().cpu().numpy(), s.detach().cpu().numpy())
    )


def _flatten_outgoing(reference: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
    outgoing = reference["outgoing"]
    valid = np.isfinite(outgoing)
    side, angle, position = np.nonzero(valid)
    coordinate = reference["grid"][position]
    points = np.empty((len(side), 2), dtype=np.float32)
    points[side == 0] = np.stack((-np.ones(np.sum(side == 0)), coordinate[side == 0]), axis=1)
    points[side == 1] = np.stack((np.ones(np.sum(side == 1)), coordinate[side == 1]), axis=1)
    points[side == 2] = np.stack((coordinate[side == 2], -np.ones(np.sum(side == 2))), axis=1)
    points[side == 3] = np.stack((coordinate[side == 3], np.ones(np.sum(side == 3))), axis=1)
    return {
        "points": points,
        "side": side.astype(np.int16),
        "angle": angle.astype(np.int16),
        "position": position.astype(np.int16),
        "direction": reference["directions"][angle].astype(np.float32),
        "value": outgoing[side, angle, position].astype(np.float32),
    }


def _evaluate_scalar(
    model: nn.Module,
    points: np.ndarray,
    directions: np.ndarray,
    weights: np.ndarray,
    device: torch.device,
    dtype: torch.dtype,
    chunk: int = 2048,
) -> np.ndarray:
    outputs = []
    with torch.no_grad():
        for start in range(0, len(points), chunk):
            stop = min(start + chunk, len(points))
            p = torch.as_tensor(points[start:stop], device=device, dtype=dtype)
            d = torch.as_tensor(directions, device=device, dtype=dtype)
            count = len(p)
            features = torch.cat(
                (p[:, None, :].expand(count, len(d), 2), d[None, :, :].expand(count, len(d), 2)), dim=2
            ).reshape(-1, 4)
            angular = model(features).reshape(count, len(d))
            scalar = torch.sum(angular * torch.as_tensor(weights, device=device, dtype=dtype)[None], dim=1)
            outputs.append(scalar.cpu().numpy())
    return np.concatenate(outputs)


def _evaluate_outgoing(model, observation, device, dtype, chunk: int = 8192) -> np.ndarray:
    output = []
    with torch.no_grad():
        for start in range(0, len(observation["value"]), chunk):
            stop = min(start + chunk, len(observation["value"]))
            features = np.column_stack((observation["points"][start:stop], observation["direction"][start:stop]))
            output.append(model(torch.as_tensor(features, device=device, dtype=dtype)).cpu().numpy())
    return np.concatenate(output)


def train(
    seed: int = 0,
    iterations: int = 2500,
    device: str = "auto",
    make_figures: bool = True,
    verbose: bool = True,
) -> dict[str, float]:
    ensure_dirs()
    if not (RESULTS / "criticality_reference.npz").exists():
        generate_reference()
    reference = np.load(RESULTS / "criticality_reference.npz")
    observation = _flatten_outgoing(reference)
    configure_plotting()
    set_seed(seed)
    dev = device_from_arg(device)
    dtype = torch.float32 if dev.type == "cuda" else torch.float64
    torch.set_default_dtype(dtype)

    directions_np, weights_np = reference["directions"], reference["weights"]
    directions = torch.as_tensor(directions_np, device=dev, dtype=dtype)
    weights = torch.as_tensor(weights_np, device=dev, dtype=dtype)
    n_angle = len(directions_np)
    scale = max(float(reference["angular_flux"].max()), 1.0e-2)
    model = CriticalityField(1.1 * scale).to(dev)
    raw_a0 = nn.Parameter(torch.tensor(_inverse_softplus(0.38 - 0.20), device=dev, dtype=dtype))
    cosine = nn.Parameter(torch.zeros(K_MODEL, device=dev, dtype=dtype))
    sine = nn.Parameter(torch.zeros(K_MODEL, device=dev, dtype=dtype))
    raw_k = nn.Parameter(torch.tensor(_inverse_softplus(0.82 - 0.20), device=dev, dtype=dtype))
    optimiser = torch.optim.Adam(
        [
            {"params": model.parameters(), "lr": 1.2e-3},
            {"params": [raw_a0, cosine, sine, raw_k], "lr": 3.5e-3},
        ]
    )

    obs_features = torch.as_tensor(
        np.column_stack((observation["points"], observation["direction"])), device=dev, dtype=dtype
    )
    obs_values = torch.as_tensor(observation["value"], device=dev, dtype=dtype)
    observation_scale = max(float(np.sqrt(np.mean(observation["value"] ** 2))), 1.0e-3)
    k_observed = float(reference["k_eff"])
    normals = np.array(((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)))
    incoming_pairs = np.array(
        [(side, angle) for side in range(4) for angle, direction in enumerate(directions_np) if direction @ normals[side] < 0.0], dtype=int
    )

    validation_axis = np.linspace(-0.95, 0.95, 27)
    xv, yv = np.meshgrid(validation_axis, validation_axis)
    validation_points_np = np.stack((xv.ravel(), yv.ravel()), axis=1)
    scalar_interpolator = RegularGridInterpolator(
        (reference["grid"], reference["grid"]), reference["scalar_flux"]
    )
    validation_truth = scalar_interpolator(validation_points_np[:, [1, 0]])
    theta_eval = np.linspace(0.0, 2.0 * np.pi, 1000, endpoint=False)
    true_radius, _ = radial_series_np(theta_eval, TRUE_A0, TRUE_COS, TRUE_SIN)
    history = {name: [] for name in ("total", "pde", "inflow", "observation", "normalisation", "k_data", "regularisation", "geometry", "k_error", "scalar")}
    snapshots: list[np.ndarray] = [_snapshot(0, raw_a0, cosine, sine, raw_k)]
    snapshot_iterations = set(np.unique(np.round(np.linspace(0, iterations, 7)).astype(int)).tolist())
    residual_scale = max(SIGMA_TOTAL * scale, 1.0e-3)

    with Timer() as timer:
        for iteration in range(1, iterations + 1):
            optimiser.zero_grad(set_to_none=True)
            n_base = 320 if dev.type == "cuda" else 144
            base = (2.0 * torch.rand((n_base, 2), device=dev, dtype=dtype) - 1.0).requires_grad_(True)
            expanded = torch.cat(
                (base[:, None, :].expand(n_base, n_angle, 2), directions[None].expand(n_base, n_angle, 2)), dim=2
            ).reshape(-1, 4)
            angular = model(expanded).reshape(n_base, n_angle)
            scalar = torch.sum(angular * weights[None], dim=1)
            chosen = torch.randint(0, n_angle, (n_base,), device=dev)
            selected = angular[torch.arange(n_base, device=dev), chosen]
            derivative = torch.autograd.grad(selected.sum(), base, create_graph=True)[0]
            a0, c, s, k_eff = _physical_parameters(raw_a0, cosine, sine, raw_k)
            indicator = smooth_indicator_torch(star_level_torch(base[:, 0], base[:, 1], a0, c, s), INTERFACE_WIDTH)
            residual = (
                torch.sum(directions[chosen] * derivative, dim=1)
                + SIGMA_TOTAL * selected
                - SIGMA_SCATTER * scalar / (2.0 * np.pi)
                - NU_SIGMA_FISSION * indicator * scalar / (2.0 * np.pi * k_eff)
            )
            pde_loss = torch.mean(residual**2) / residual_scale**2
            normalisation_loss = (4.0 * torch.mean(scalar) - 1.0) ** 2

            obs_index = torch.randint(0, len(obs_values), (768 if dev.type == "cuda" else 384,), device=dev)
            observation_loss = torch.mean((model(obs_features[obs_index]) - obs_values[obs_index]) ** 2) / observation_scale**2

            pair = incoming_pairs[np.random.randint(0, len(incoming_pairs), size=384 if dev.type == "cuda" else 192)]
            pair_t = torch.as_tensor(pair, device=dev)
            coordinate = 2.0 * torch.rand(len(pair), device=dev, dtype=dtype) - 1.0
            inflow_points = torch.empty((len(pair), 2), device=dev, dtype=dtype)
            for side in range(4):
                mask = pair_t[:, 0] == side
                if side == 0:
                    inflow_points[mask] = torch.stack((-torch.ones_like(coordinate[mask]), coordinate[mask]), dim=1)
                elif side == 1:
                    inflow_points[mask] = torch.stack((torch.ones_like(coordinate[mask]), coordinate[mask]), dim=1)
                elif side == 2:
                    inflow_points[mask] = torch.stack((coordinate[mask], -torch.ones_like(coordinate[mask])), dim=1)
                else:
                    inflow_points[mask] = torch.stack((coordinate[mask], torch.ones_like(coordinate[mask])), dim=1)
            inflow_features = torch.cat((inflow_points, directions[pair_t[:, 1]]), dim=1)
            inflow_loss = torch.mean(model(inflow_features) ** 2) / observation_scale**2
            k_data_loss = ((k_eff - k_observed) / k_observed) ** 2

            mode = torch.arange(1, K_MODEL + 1, device=dev, dtype=dtype)
            spectral = torch.sum(mode**4 * (c**2 + s**2))
            theta_penalty = torch.linspace(0.0, 2.0 * np.pi, 192, device=dev, dtype=dtype)
            radius_penalty, _ = radial_series_torch(theta_penalty, a0, c, s)
            positivity = torch.mean(torch.relu(0.20 - radius_penalty) ** 2)
            regularisation = 2.0e-4 * spectral + 20.0 * positivity
            total = pde_loss + 2.0 * inflow_loss + 8.0 * observation_loss + 4.0 * normalisation_loss + 100.0 * k_data_loss + regularisation
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimiser.step()

            for key, value in (("total", total), ("pde", pde_loss), ("inflow", inflow_loss), ("observation", observation_loss), ("normalisation", normalisation_loss), ("k_data", k_data_loss), ("regularisation", regularisation)):
                history[key].append(float(value.detach().cpu()))
            if iteration == 1 or iteration % 100 == 0 or iteration == iterations:
                validation_prediction = _evaluate_scalar(model, validation_points_np, directions_np, weights_np, dev, dtype)
                with torch.no_grad():
                    learned_radius, _ = radial_series_np(theta_eval, float(a0.detach().cpu()), c.detach().cpu().numpy(), s.detach().cpu().numpy())
                history["geometry"].append(float(np.sqrt(np.mean((learned_radius - true_radius) ** 2))))
                history["k_error"].append(abs(float(k_eff.detach().cpu()) - k_observed))
                history["scalar"].append(relative_l2(validation_prediction, validation_truth))
            else:
                history["geometry"].append(np.nan); history["k_error"].append(np.nan); history["scalar"].append(np.nan)
            if iteration in snapshot_iterations:
                snapshots.append(_snapshot(iteration, raw_a0, cosine, sine, raw_k))
            if verbose and (iteration == 1 or iteration % max(1, iterations // 10) == 0):
                print(f"criticality seed={seed} it={iteration:5d} total={float(total):.3e} a0={float(a0):.4f} k={float(k_eff):.6f} device={dev}")

    a0, c, s, k_eff = _physical_parameters(raw_a0, cosine, sine, raw_k)
    grid = reference["grid"]
    xx, yy = np.meshgrid(grid, grid)
    grid_points = np.stack((xx.ravel(), yy.ravel()), axis=1)
    scalar_prediction = _evaluate_scalar(model, grid_points, directions_np, weights_np, dev, dtype).reshape(xx.shape)
    outgoing_prediction = _evaluate_outgoing(model, observation, dev, dtype)
    indicator_prediction = smooth_indicator_np(star_level_np(xx, yy, float(a0.detach().cpu()), c.detach().cpu().numpy(), s.detach().cpu().numpy()), INTERFACE_WIDTH)
    fission_prediction = NU_SIGMA_FISSION * indicator_prediction * scalar_prediction
    learned_radius, _ = radial_series_np(theta_eval, float(a0.detach().cpu()), c.detach().cpu().numpy(), s.detach().cpu().numpy())
    metrics = {
        "geometry_rms": float(np.sqrt(np.mean((learned_radius - true_radius) ** 2))),
        "scalar_flux_relative_l2": relative_l2(scalar_prediction, reference["scalar_flux"]),
        "fission_source_relative_l2": relative_l2(fission_prediction, reference["fission_source"]),
        "outgoing_relative_l2": relative_l2(outgoing_prediction, observation["value"]),
        "k_eff_true": k_observed,
        "k_eff_recovered": float(k_eff.detach().cpu()),
        "k_eff_absolute_error": abs(float(k_eff.detach().cpu()) - k_observed),
        "k_eff_error_pcm": 1.0e5 * abs(float(k_eff.detach().cpu()) - k_observed) / k_observed,
        **RunMetadata(case="criticality", seed=seed, iterations=iterations, runtime_seconds=timer.elapsed, device=str(dev), dtype=str(dtype)).as_dict(),
    }
    stem = f"criticality_seed{seed}"
    np.savez_compressed(
        RESULTS / f"{stem}.npz",
        **{key: np.asarray(value) for key, value in history.items()},
        snapshots=np.stack(snapshots), grid=grid,
        scalar_true=reference["scalar_flux"], scalar_pred=scalar_prediction,
        fission_true=reference["fission_source"], fission_pred=fission_prediction,
        outgoing_true=observation["value"], outgoing_pred=outgoing_prediction,
        outgoing_side=observation["side"], outgoing_angle=observation["angle"], outgoing_position=observation["position"],
        a0=np.array(float(a0.detach().cpu())), cosine=c.detach().cpu().numpy(), sine=s.detach().cpu().numpy(), k_eff=np.array(float(k_eff.detach().cpu())),
    )
    torch.save({"model": model.state_dict(), "scale": model.scale, "a0": a0.detach().cpu(), "cosine": c.detach().cpu(), "sine": s.detach().cpu(), "k_eff": k_eff.detach().cpu()}, CHECKPOINTS / f"{stem}.pt")
    save_json(RESULTS / f"{stem}.json", metrics)
    if make_figures:
        plot(seed)
    return metrics


def _snapshot_radius(theta: np.ndarray, snapshot: np.ndarray) -> np.ndarray:
    return radial_series_np(theta, snapshot[1], snapshot[3:7], snapshot[7:11])[0]


def _integrated_leakage(data, values, side, n_position, directions, weights):
    result = np.zeros(n_position)
    normals = np.array(((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)))
    for index, value in enumerate(values):
        if data["outgoing_side"][index] != side:
            continue
        angle = int(data["outgoing_angle"][index])
        result[int(data["outgoing_position"][index])] += value * weights[angle] * (directions[angle] @ normals[side])
    return result


def plot(seed: int = 0) -> None:
    configure_plotting()
    data = np.load(RESULTS / f"criticality_seed{seed}.npz")
    reference = np.load(RESULTS / "criticality_reference.npz")
    grid = data["grid"]; xx, yy = np.meshgrid(grid, grid)
    theta = np.linspace(0.0, 2.0 * np.pi, 800, endpoint=False)
    true_radius, _ = radial_series_np(theta, TRUE_A0, TRUE_COS, TRUE_SIN)
    learned_radius, _ = radial_series_np(theta, float(data["a0"]), data["cosine"], data["sine"])
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.4), constrained_layout=True)
    colours = plt.cm.viridis(np.linspace(0.15, 0.9, len(data["snapshots"])))
    for colour, snapshot in zip(colours, data["snapshots"]):
        radius = _snapshot_radius(theta, snapshot); axes[0, 0].plot(radius * np.cos(theta), radius * np.sin(theta), color=colour, label=f"{int(snapshot[0])}")
    axes[0, 0].plot(true_radius * np.cos(theta), true_radius * np.sin(theta), "--", color=TRUTH_COLOR, lw=2.0, label="truth")
    axes[0, 0].set_xlim(-1, 1); axes[0, 0].set_ylim(-1, 1); axes[0, 0].set_aspect("equal"); axes[0, 0].set_title("(a) Fissile boundary during optimisation"); axes[0, 0].legend(title="iteration", ncol=2, fontsize=6.5, title_fontsize=7)
    fission_vmax = max(float(data["fission_true"].max()), float(data["fission_pred"].max()))
    image = axes[0, 1].pcolormesh(xx, yy, data["fission_true"], shading="auto", cmap="plasma", vmin=0.0, vmax=fission_vmax); axes[0, 1].set_aspect("equal"); axes[0, 1].set_title("(b) Reference fission source"); fig.colorbar(image, ax=axes[0, 1], fraction=0.046)
    image = axes[0, 2].pcolormesh(xx, yy, data["fission_pred"], shading="auto", cmap="plasma", vmin=0.0, vmax=fission_vmax); axes[0, 2].contour(xx, yy, data["fission_true"], levels=[0.5 * data["fission_true"].max()], colors=["white"], linestyles="--"); axes[0, 2].set_aspect("equal"); axes[0, 2].set_title("(c) Reconstructed fission source"); fig.colorbar(image, ax=axes[0, 2], fraction=0.046)
    vmax = max(float(data["scalar_true"].max()), float(data["scalar_pred"].max()))
    for axis, field, title in ((axes[1, 0], data["scalar_true"], r"(d) Reference $\phi^\star$"), (axes[1, 1], data["scalar_pred"], r"(e) Neural $\phi_w$")):
        image = axis.pcolormesh(xx, yy, field, shading="auto", cmap="viridis", vmin=0.0, vmax=vmax); axis.set_aspect("equal"); axis.set_title(title); fig.colorbar(image, ax=axis, fraction=0.046)
    image = axes[1, 2].pcolormesh(xx, yy, np.abs(data["scalar_pred"] - data["scalar_true"]), shading="auto", cmap="magma"); axes[1, 2].set_aspect("equal"); axes[1, 2].set_title(r"(f) $|\phi_w-\phi^\star|$"); fig.colorbar(image, ax=axes[1, 2], fraction=0.046)
    save_figure(fig, "criticality_geometry_state.pdf")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.25), constrained_layout=True)
    for side, label in enumerate(("left", "right", "bottom", "top")):
        true = _integrated_leakage(data, data["outgoing_true"], side, len(grid), reference["directions"], reference["weights"])
        pred = _integrated_leakage(data, data["outgoing_pred"], side, len(grid), reference["directions"], reference["weights"])
        axes[0].plot(grid, true, label=label); axes[1].plot(grid, pred, label=label)
    axes[0].set_title("(a) Synthetic outgoing leakage"); axes[1].set_title("(b) Reconstructed outgoing leakage")
    for axis in axes: axis.set_xlabel("boundary coordinate"); axis.set_ylabel("leakage"); axis.legend(ncol=2)
    save_figure(fig, "criticality_observations.pdf")

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.35), constrained_layout=True)
    for name, label, colour in (("total", "total", TRUTH_COLOR), ("pde", "PDE", DATA_COLOR), ("observation", "outgoing data", REC_COLOR), ("normalisation", "normalisation", ACCENT_COLOR)):
        axes[0].semilogy(np.maximum(data[name], 1.0e-16), color=colour, label=label)
    axes[0].set_title("(a) Loss components"); axes[0].set_xlabel("iteration"); axes[0].set_ylabel("empirical loss"); axes[0].legend()
    index = np.flatnonzero(np.isfinite(data["geometry"]))
    axes[1].semilogy(index, data["geometry"][index], color=REC_COLOR, label="geometry RMS"); axes[1].semilogy(index, data["scalar"][index], color=DATA_COLOR, label="scalar-flux relative $L^2$"); axes[1].semilogy(index, data["k_error"][index], color=ACCENT_COLOR, label=r"$|\widehat k-k^\star|$")
    axes[1].set_title("(b) Reconstruction errors"); axes[1].set_xlabel("iteration"); axes[1].set_ylabel("error"); axes[1].legend()
    snapshots = data["snapshots"]; axes[2].plot(snapshots[:, 0], snapshots[:, 2], "o-", color=REC_COLOR, label=r"$\widehat k_{\rm eff}$"); axes[2].axhline(float(reference["k_eff"]), color=TRUTH_COLOR, linestyle="--", label=r"$k_{\rm eff}^\star$")
    axes[2].set_title(r"(c) $k_{\rm eff}$ convergence"); axes[2].set_xlabel("iteration"); axes[2].set_ylabel(r"$k_{\rm eff}$"); axes[2].legend()
    save_figure(fig, "criticality_diagnostics.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=2500)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.plot_only: plot(args.seed)
    else: print(train(args.seed, args.iterations, args.device, not args.no_figures, not args.quiet))


if __name__ == "__main__":
    main()

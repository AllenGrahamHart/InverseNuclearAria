"""Experiment III: time-dependent planar transport inverse source PINN."""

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
from .transport_reference import (
    FINAL_TIME,
    INTERFACE_WIDTH,
    NU_SIGMA_FISSION,
    SIGMA_SCATTER,
    SIGMA_TOTAL,
    SPEED,
    TRUE_A0,
    TRUE_COS,
    TRUE_INTENSITY,
    TRUE_SIN,
    generate_reference,
)


K_MODEL = 4


class TransportField(nn.Module):
    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = scale
        self.mlp = MLP(5, width=72, depth=4)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # features=(x,y,omega_x,omega_y,t), with t in physical units.
        normalised = features.clone()
        normalised[:, 4] = 2.0 * features[:, 4] / FINAL_TIME - 1.0
        return (
            self.scale
            * (features[:, 4] / FINAL_TIME)
            * torch.nn.functional.softplus(self.mlp(normalised).squeeze(-1))
        )


def _inverse_softplus(value: float) -> float:
    return math.log(math.expm1(value))


def _physical_parameters(raw_a0, cosine, sine, raw_intensity):
    return (
        0.18 + torch.nn.functional.softplus(raw_a0),
        cosine,
        sine,
        0.50 + torch.nn.functional.softplus(raw_intensity),
    )


def _source_time_torch(time: torch.Tensor) -> torch.Tensor:
    return 1.0 - torch.exp(-7.0 * time)


def _snapshot(iteration, raw_a0, cosine, sine, raw_intensity) -> np.ndarray:
    a0, c, s, intensity = _physical_parameters(raw_a0, cosine, sine, raw_intensity)
    return np.concatenate(
        ([float(iteration), float(a0.detach().cpu()), float(intensity.detach().cpu())], c.detach().cpu().numpy(), s.detach().cpu().numpy())
    )


def _flatten_outgoing(reference: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
    outgoing = reference["outgoing"]
    valid = np.isfinite(outgoing)
    time_index, side, angle, position = np.nonzero(valid)
    coordinate = reference["grid"][position]
    points = np.empty((len(time_index), 2), dtype=np.float32)
    points[side == 0] = np.stack((-np.ones(np.sum(side == 0)), coordinate[side == 0]), axis=1)
    points[side == 1] = np.stack((np.ones(np.sum(side == 1)), coordinate[side == 1]), axis=1)
    points[side == 2] = np.stack((coordinate[side == 2], -np.ones(np.sum(side == 2))), axis=1)
    points[side == 3] = np.stack((coordinate[side == 3], np.ones(np.sum(side == 3))), axis=1)
    return {
        "points": points,
        "time": reference["times"][time_index].astype(np.float32),
        "side": side.astype(np.int16),
        "angle": angle.astype(np.int16),
        "position": position.astype(np.int16),
        "direction": reference["directions"][angle].astype(np.float32),
        "value": outgoing[time_index, side, angle, position].astype(np.float32),
    }


def _evaluate_scalar(
    model: nn.Module,
    points: np.ndarray,
    times: np.ndarray,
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
            t = torch.as_tensor(times[start:stop], device=device, dtype=dtype)
            d = torch.as_tensor(directions, device=device, dtype=dtype)
            count = len(p)
            features = torch.cat(
                (
                    p[:, None, :].expand(count, len(d), 2),
                    d[None, :, :].expand(count, len(d), 2),
                    t[:, None, None].expand(count, len(d), 1),
                ),
                dim=2,
            ).reshape(-1, 5)
            angular = model(features).reshape(count, len(d))
            scalar = torch.sum(
                angular * torch.as_tensor(weights, device=device, dtype=dtype)[None, :], dim=1
            )
            outputs.append(scalar.cpu().numpy())
    return np.concatenate(outputs)


def _evaluate_outgoing(
    model: nn.Module,
    observation: dict[str, np.ndarray],
    device: torch.device,
    dtype: torch.dtype,
    chunk: int = 8192,
) -> np.ndarray:
    result = []
    with torch.no_grad():
        for start in range(0, len(observation["value"]), chunk):
            stop = min(start + chunk, len(observation["value"]))
            features = np.column_stack(
                (
                    observation["points"][start:stop],
                    observation["direction"][start:stop],
                    observation["time"][start:stop],
                )
            )
            result.append(
                model(torch.as_tensor(features, device=device, dtype=dtype)).cpu().numpy()
            )
    return np.concatenate(result)


def train(
    seed: int = 0,
    iterations: int = 6000,
    device: str = "auto",
    make_figures: bool = True,
    verbose: bool = True,
) -> dict[str, float]:
    ensure_dirs()
    if not (RESULTS / "transport_reference.npz").exists():
        generate_reference()
    reference = np.load(RESULTS / "transport_reference.npz")
    observation = _flatten_outgoing(reference)
    configure_plotting()
    set_seed(seed)
    dev = device_from_arg(device)
    dtype = torch.float32 if dev.type == "cuda" else torch.float64
    torch.set_default_dtype(dtype)

    directions_np = reference["directions"]
    weights_np = reference["weights"]
    directions = torch.as_tensor(directions_np, device=dev, dtype=dtype)
    weights = torch.as_tensor(weights_np, device=dev, dtype=dtype)
    n_angle = len(directions_np)
    angular_scale = max(float(np.nanmax(reference["angular_snapshots"])), 1.0e-2)
    model = TransportField(scale=1.2 * angular_scale).to(dev)
    raw_a0 = nn.Parameter(torch.tensor(_inverse_softplus(0.31 - 0.18), device=dev, dtype=dtype))
    cosine = nn.Parameter(torch.zeros(K_MODEL, device=dev, dtype=dtype))
    sine = nn.Parameter(torch.zeros(K_MODEL, device=dev, dtype=dtype))
    raw_intensity = nn.Parameter(torch.tensor(_inverse_softplus(2.8 - 0.5), device=dev, dtype=dtype))
    state_optimiser = torch.optim.Adam(model.parameters(), lr=1.2e-3)
    inverse_optimiser = torch.optim.Adam([raw_a0, cosine, sine, raw_intensity], lr=4.0e-3)

    obs_features_np = np.column_stack(
        (observation["points"], observation["direction"], observation["time"])
    )
    obs_features = torch.as_tensor(obs_features_np, device=dev, dtype=dtype)
    obs_values = torch.as_tensor(observation["value"], device=dev, dtype=dtype)
    observation_scale = max(float(np.sqrt(np.mean(observation["value"] ** 2))), 1.0e-3)
    observation_sampling_weight = 0.05 + (obs_values / torch.max(obs_values)) ** 2

    # Sparse time-resolved in-core scalar-flux monitors stabilise the source
    # inversion against the weak zero-source basin of boundary-only training.
    sensor_axis = np.linspace(-0.65, 0.65, 5)
    sensor_x, sensor_y = np.meshgrid(sensor_axis, sensor_axis)
    sensor_space = np.stack((sensor_x.ravel(), sensor_y.ravel()), axis=1)
    sensor_times_unique = np.array((0.20, 0.40, 0.60, 0.80))
    sensor_points_np = np.tile(sensor_space, (len(sensor_times_unique), 1))
    sensor_times_np = np.repeat(sensor_times_unique, len(sensor_space))
    sensor_reference_interpolator = RegularGridInterpolator(
        (reference["times"], reference["grid"], reference["grid"]),
        reference["scalar_flux"],
    )
    sensor_values_np = sensor_reference_interpolator(
        np.column_stack((sensor_times_np, sensor_points_np[:, 1], sensor_points_np[:, 0]))
    )
    sensor_points = torch.as_tensor(sensor_points_np, device=dev, dtype=dtype)
    sensor_times = torch.as_tensor(sensor_times_np, device=dev, dtype=dtype)
    sensor_values = torch.as_tensor(sensor_values_np, device=dev, dtype=dtype)
    sensor_scale = max(float(np.sqrt(np.mean(sensor_values_np**2))), 1.0e-3)

    normals = np.array(((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)))
    incoming_pairs = np.array(
        [(side, angle) for side in range(4) for angle, direction in enumerate(directions_np) if direction @ normals[side] < 0.0],
        dtype=int,
    )

    # Coarse validation of the final scalar flux, independent of training samples.
    validation_axis = np.linspace(-0.95, 0.95, 27)
    xv, yv = np.meshgrid(validation_axis, validation_axis)
    validation_points_np = np.stack((xv.ravel(), yv.ravel()), axis=1)
    scalar_interpolator = RegularGridInterpolator(
        (reference["grid"], reference["grid"]), reference["scalar_flux"][-1]
    )
    validation_truth = scalar_interpolator(validation_points_np[:, [1, 0]])
    validation_times = np.full(len(validation_points_np), FINAL_TIME)
    theta_eval = np.linspace(0.0, 2.0 * np.pi, 1000, endpoint=False)
    true_radius, _ = radial_series_np(theta_eval, TRUE_A0, TRUE_COS, TRUE_SIN)

    history = {name: [] for name in ("total", "pde", "inflow", "observation", "sensor", "regularisation", "geometry", "intensity_error", "scalar")}
    snapshots: list[np.ndarray] = [_snapshot(0, raw_a0, cosine, sine, raw_intensity)]
    snapshot_iterations = set(
        np.unique(np.round(np.linspace(0, iterations, 7)).astype(int)).tolist()
    )
    production = SIGMA_SCATTER + NU_SIGMA_FISSION
    residual_scale = TRUE_INTENSITY / (2.0 * np.pi)

    with Timer() as timer:
        for iteration in range(1, iterations + 1):
            state_optimiser.zero_grad(set_to_none=True)
            inverse_optimiser.zero_grad(set_to_none=True)
            n_base = 256 if dev.type == "cuda" else 128
            base = torch.empty((n_base, 3), device=dev, dtype=dtype)
            base[:, :2] = 2.0 * torch.rand((n_base, 2), device=dev, dtype=dtype) - 1.0
            base[:, 2] = FINAL_TIME * (0.02 + 0.98 * torch.rand(n_base, device=dev, dtype=dtype))
            base.requires_grad_(True)
            expanded = torch.cat(
                (
                    base[:, None, :2].expand(n_base, n_angle, 2),
                    directions[None, :, :].expand(n_base, n_angle, 2),
                    base[:, None, 2:3].expand(n_base, n_angle, 1),
                ),
                dim=2,
            ).reshape(-1, 5)
            angular = model(expanded).reshape(n_base, n_angle)
            scalar = torch.sum(angular * weights[None, :], dim=1)
            chosen = torch.randint(0, n_angle, (n_base,), device=dev)
            selected = angular[torch.arange(n_base, device=dev), chosen]
            derivative = torch.autograd.grad(selected.sum(), base, create_graph=True)[0]
            selected_direction = directions[chosen]
            a0, c, s, intensity = _physical_parameters(raw_a0, cosine, sine, raw_intensity)
            indicator = smooth_indicator_torch(
                star_level_torch(base[:, 0], base[:, 1], a0, c, s), INTERFACE_WIDTH
            )
            source = intensity * indicator * _source_time_torch(base[:, 2]) / (2.0 * np.pi)
            residual = (
                derivative[:, 2] / SPEED
                + torch.sum(selected_direction * derivative[:, :2], dim=1)
                + SIGMA_TOTAL * selected
                - production * scalar / (2.0 * np.pi)
                - source
            )
            pde_loss = torch.mean(residual**2) / residual_scale**2

            obs_index = torch.multinomial(
                observation_sampling_weight,
                768 if dev.type == "cuda" else 384,
                replacement=True,
            )
            obs_prediction = model(obs_features[obs_index])
            observation_loss = torch.mean(
                (obs_prediction - obs_values[obs_index]) ** 2
                / (obs_values[obs_index] ** 2 + (0.10 * observation_scale) ** 2)
            )

            sensor_count = len(sensor_points)
            sensor_features = torch.cat(
                (
                    sensor_points[:, None, :].expand(sensor_count, n_angle, 2),
                    directions[None, :, :].expand(sensor_count, n_angle, 2),
                    sensor_times[:, None, None].expand(sensor_count, n_angle, 1),
                ),
                dim=2,
            ).reshape(-1, 5)
            sensor_angular = model(sensor_features).reshape(sensor_count, n_angle)
            sensor_prediction = torch.sum(sensor_angular * weights[None, :], dim=1)
            sensor_loss = torch.mean((sensor_prediction - sensor_values) ** 2) / sensor_scale**2

            pair_index = np.random.randint(0, len(incoming_pairs), size=384 if dev.type == "cuda" else 192)
            pair = incoming_pairs[pair_index]
            coordinate = 2.0 * torch.rand(len(pair), device=dev, dtype=dtype) - 1.0
            inflow_points = torch.empty((len(pair), 2), device=dev, dtype=dtype)
            pair_t = torch.as_tensor(pair, device=dev)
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
            inflow_time = FINAL_TIME * torch.rand(len(pair), device=dev, dtype=dtype)
            inflow_features = torch.cat(
                (inflow_points, directions[pair_t[:, 1]], inflow_time[:, None]), dim=1
            )
            inflow_loss = torch.mean(model(inflow_features) ** 2) / observation_scale**2

            k = torch.arange(1, K_MODEL + 1, device=dev, dtype=dtype)
            spectral = torch.sum(k**4 * (c**2 + s**2))
            theta_penalty = torch.linspace(0.0, 2.0 * np.pi, 192, device=dev, dtype=dtype)
            radius_penalty, _ = radial_series_torch(theta_penalty, a0, c, s)
            positivity = torch.mean(torch.relu(0.18 - radius_penalty) ** 2)
            regularisation = 2.0e-4 * spectral + 20.0 * positivity
            total = pde_loss + 2.0 * inflow_loss + 6.0 * observation_loss + 8.0 * sensor_loss + regularisation
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            state_optimiser.step()
            # First fit a non-trivial transport field for the initial source;
            # otherwise the all-zero state/source is an attractive local basin.
            if iteration > min(400, max(50, iterations // 10)):
                inverse_optimiser.step()

            for key, value in (
                ("total", total), ("pde", pde_loss), ("inflow", inflow_loss),
                ("observation", observation_loss), ("sensor", sensor_loss), ("regularisation", regularisation),
            ):
                history[key].append(float(value.detach().cpu()))
            if iteration == 1 or iteration % 100 == 0 or iteration == iterations:
                validation_prediction = _evaluate_scalar(
                    model, validation_points_np, validation_times, directions_np, weights_np, dev, dtype
                )
                with torch.no_grad():
                    learned_radius, _ = radial_series_np(
                        theta_eval, float(a0.detach().cpu()), c.detach().cpu().numpy(), s.detach().cpu().numpy()
                    )
                history["geometry"].append(float(np.sqrt(np.mean((learned_radius - true_radius) ** 2))))
                history["intensity_error"].append(abs(float(intensity.detach().cpu()) - TRUE_INTENSITY) / TRUE_INTENSITY)
                history["scalar"].append(relative_l2(validation_prediction, validation_truth))
            else:
                history["geometry"].append(np.nan); history["intensity_error"].append(np.nan); history["scalar"].append(np.nan)
            if iteration in snapshot_iterations:
                snapshots.append(_snapshot(iteration, raw_a0, cosine, sine, raw_intensity))
            if verbose and (iteration == 1 or iteration % max(1, iterations // 10) == 0):
                print(
                    f"transport seed={seed} it={iteration:5d} total={float(total):.3e} "
                    f"a0={float(a0):.4f} s0={float(intensity):.4f} device={dev}"
                )

    a0, c, s, intensity = _physical_parameters(raw_a0, cosine, sine, raw_intensity)
    grid = reference["grid"]
    xx, yy = np.meshgrid(grid, grid)
    grid_points = np.stack((xx.ravel(), yy.ravel()), axis=1)
    selected_time_indices = np.array([len(reference["times"]) // 2, len(reference["times"]) - 1])
    selected_times = reference["times"][selected_time_indices]
    scalar_prediction = np.stack(
        [
            _evaluate_scalar(model, grid_points, np.full(len(grid_points), time), directions_np, weights_np, dev, dtype).reshape(xx.shape)
            for time in selected_times
        ]
    )
    scalar_truth = reference["scalar_flux"][selected_time_indices]
    outgoing_prediction = _evaluate_outgoing(model, observation, dev, dtype)
    sensor_prediction_np = _evaluate_scalar(
        model, sensor_points_np, sensor_times_np, directions_np, weights_np, dev, dtype
    )
    learned_radius, _ = radial_series_np(theta_eval, float(a0.detach().cpu()), c.detach().cpu().numpy(), s.detach().cpu().numpy())
    metrics = {
        "geometry_rms": float(np.sqrt(np.mean((learned_radius - true_radius) ** 2))),
        "final_scalar_relative_l2": relative_l2(scalar_prediction[-1], scalar_truth[-1]),
        "outgoing_relative_l2": relative_l2(outgoing_prediction, observation["value"]),
        "sensor_relative_l2": relative_l2(sensor_prediction_np, sensor_values_np),
        "intensity_true": TRUE_INTENSITY,
        "intensity_recovered": float(intensity.detach().cpu()),
        "intensity_relative_error": abs(float(intensity.detach().cpu()) - TRUE_INTENSITY) / TRUE_INTENSITY,
        **RunMetadata(
            case="transport_source", seed=seed, iterations=iterations,
            runtime_seconds=timer.elapsed, device=str(dev), dtype=str(dtype)
        ).as_dict(),
    }
    stem = f"transport_seed{seed}"
    np.savez_compressed(
        RESULTS / f"{stem}.npz",
        **{key: np.asarray(value) for key, value in history.items()},
        snapshots=np.stack(snapshots),
        grid=grid,
        selected_times=selected_times,
        scalar_true=scalar_truth,
        scalar_pred=scalar_prediction,
        outgoing_true=observation["value"],
        outgoing_pred=outgoing_prediction,
        outgoing_time=observation["time"],
        outgoing_side=observation["side"],
        outgoing_angle=observation["angle"],
        outgoing_position=observation["position"],
        sensor_points=sensor_points_np,
        sensor_times=sensor_times_np,
        sensor_true=sensor_values_np,
        sensor_pred=sensor_prediction_np,
        a0=np.array(float(a0.detach().cpu())), cosine=c.detach().cpu().numpy(), sine=s.detach().cpu().numpy(),
        intensity=np.array(float(intensity.detach().cpu())),
    )
    torch.save(
        {"model": model.state_dict(), "scale": model.scale, "a0": a0.detach().cpu(), "cosine": c.detach().cpu(), "sine": s.detach().cpu(), "intensity": intensity.detach().cpu()},
        CHECKPOINTS / f"{stem}.pt",
    )
    save_json(RESULTS / f"{stem}.json", metrics)
    if make_figures:
        plot(seed)
    return metrics


def _snapshot_radius(theta: np.ndarray, snapshot: np.ndarray) -> np.ndarray:
    return radial_series_np(theta, snapshot[1], snapshot[3:7], snapshot[7:11])[0]


def _integrated_detector(data: np.lib.npyio.NpzFile, values: np.ndarray, side: int, n_time: int, n_position: int, directions: np.ndarray, weights: np.ndarray) -> np.ndarray:
    result = np.zeros((n_time, n_position))
    normals = np.array(((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)))
    mask = data["outgoing_side"] == side
    angle = data["outgoing_angle"][mask].astype(int)
    position = data["outgoing_position"][mask].astype(int)
    observed_times = np.unique(data["outgoing_time"])
    time_index = np.searchsorted(observed_times, data["outgoing_time"][mask])
    cosine = directions[angle] @ normals[side]
    contribution = np.asarray(values)[mask] * weights[angle] * cosine
    np.add.at(result, (time_index, position), contribution)
    return result


def plot(seed: int = 0) -> None:
    configure_plotting()
    data = np.load(RESULTS / f"transport_seed{seed}.npz")
    reference = np.load(RESULTS / "transport_reference.npz")
    grid = data["grid"]
    xx, yy = np.meshgrid(grid, grid)
    truth, prediction = data["scalar_true"][-1], data["scalar_pred"][-1]
    theta = np.linspace(0.0, 2.0 * np.pi, 800, endpoint=False)
    true_radius, _ = radial_series_np(theta, TRUE_A0, TRUE_COS, TRUE_SIN)
    learned_radius, _ = radial_series_np(theta, float(data["a0"]), data["cosine"], data["sine"])

    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.4), constrained_layout=True)
    colours = plt.cm.viridis(np.linspace(0.15, 0.9, len(data["snapshots"])))
    for colour, snapshot in zip(colours, data["snapshots"]):
        radius = _snapshot_radius(theta, snapshot)
        axes[0, 0].plot(radius * np.cos(theta), radius * np.sin(theta), color=colour, label=f"{int(snapshot[0])}")
    axes[0, 0].plot(true_radius * np.cos(theta), true_radius * np.sin(theta), "--", color=TRUTH_COLOR, lw=2.0, label="truth")
    axes[0, 0].set_xlim(-1, 1); axes[0, 0].set_ylim(-1, 1); axes[0, 0].set_aspect("equal"); axes[0, 0].set_title("(a) Source boundary during optimisation")
    axes[0, 0].legend(title="iteration", ncol=2, fontsize=6.5, title_fontsize=7)
    source_true = TRUE_INTENSITY * smooth_indicator_np(star_level_np(xx, yy, TRUE_A0, TRUE_COS, TRUE_SIN), INTERFACE_WIDTH)
    source_pred = float(data["intensity"]) * smooth_indicator_np(star_level_np(xx, yy, float(data["a0"]), data["cosine"], data["sine"]), INTERFACE_WIDTH)
    source_vmax = max(float(source_true.max()), float(source_pred.max()))
    image = axes[0, 1].pcolormesh(xx, yy, source_true, shading="auto", cmap="plasma", vmin=0.0, vmax=source_vmax)
    axes[0, 1].set_aspect("equal"); axes[0, 1].set_title(r"(b) True source $q^\star$"); fig.colorbar(image, ax=axes[0, 1], fraction=0.046)
    image = axes[0, 2].pcolormesh(xx, yy, source_pred, shading="auto", cmap="plasma", vmin=0.0, vmax=source_vmax)
    axes[0, 2].plot(true_radius * np.cos(theta), true_radius * np.sin(theta), "--", color="white", lw=1.1)
    axes[0, 2].set_aspect("equal"); axes[0, 2].set_title(r"(c) Reconstructed source $\widehat q$"); fig.colorbar(image, ax=axes[0, 2], fraction=0.046)
    vmax = max(float(truth.max()), float(prediction.max()))
    for axis, field, title in ((axes[1, 0], truth, r"(d) Reference $\phi^\star(\cdot,T)$"), (axes[1, 1], prediction, r"(e) Neural $\phi_w(\cdot,T)$")):
        image = axis.pcolormesh(xx, yy, field, shading="auto", cmap="viridis", vmin=0.0, vmax=vmax); axis.set_aspect("equal"); axis.set_title(title); fig.colorbar(image, ax=axis, fraction=0.046)
    image = axes[1, 2].pcolormesh(xx, yy, np.abs(prediction - truth), shading="auto", cmap="magma"); axes[1, 2].set_aspect("equal"); axes[1, 2].set_title(r"(f) $|\phi_w-\phi^\star|$"); fig.colorbar(image, ax=axes[1, 2], fraction=0.046)
    save_figure(fig, "transport_geometry_state.pdf")

    n_time = len(reference["times"]); n_position = len(reference["grid"])
    side = 3
    leakage_true = _integrated_detector(data, data["outgoing_true"], side, n_time, n_position, reference["directions"], reference["weights"])
    leakage_pred = _integrated_detector(data, data["outgoing_pred"], side, n_time, n_position, reference["directions"], reference["weights"])
    extent = [grid.min(), grid.max(), reference["times"].min(), reference["times"].max()]
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.2), constrained_layout=True)
    vmax = max(float(leakage_true.max()), float(leakage_pred.max()))
    for axis, field, title in ((axes[0, 0], leakage_true, "(a) Synthetic top leakage"), (axes[0, 1], leakage_pred, "(b) Reconstructed top leakage")):
        image = axis.imshow(field, origin="lower", aspect="auto", extent=extent, cmap="viridis", vmin=0.0, vmax=vmax); axis.set_title(title); axis.set_xlabel("boundary coordinate"); axis.set_ylabel("time"); fig.colorbar(image, ax=axis, fraction=0.046)
    image = axes[0, 2].imshow(np.abs(leakage_pred - leakage_true), origin="lower", aspect="auto", extent=extent, cmap="magma"); axes[0, 2].set_title("(c) Absolute leakage error"); axes[0, 2].set_xlabel("boundary coordinate"); axes[0, 2].set_ylabel("time"); fig.colorbar(image, ax=axes[0, 2], fraction=0.046)

    # One representative angular slice makes explicit what is hidden by the
    # scalar-flux reduction in the state figure.
    checkpoint = torch.load(CHECKPOINTS / f"transport_seed{seed}.pt", map_location="cpu", weights_only=False)
    torch.set_default_dtype(torch.float32)
    angular_model = TransportField(checkpoint["scale"])
    angular_model.load_state_dict(checkpoint["model"])
    angular_model.eval()
    angle_index = int(np.argmax(reference["directions"][:, 0]))
    direction = reference["directions"][angle_index]
    angular_features = np.column_stack(
        (xx.ravel(), yy.ravel(), np.full(xx.size, direction[0]), np.full(xx.size, direction[1]), np.full(xx.size, FINAL_TIME))
    )
    with torch.no_grad():
        angular_prediction = angular_model(torch.as_tensor(angular_features, dtype=torch.float32)).numpy().reshape(xx.shape)
    angular_truth = reference["angular_snapshots"][-1, angle_index]
    angular_vmax = max(float(angular_truth.max()), float(angular_prediction.max()))
    for axis, field, title in (
        (axes[1, 0], angular_truth, rf"(d) Reference $\psi^\star$, $\omega=({direction[0]:.2f},{direction[1]:.2f})$"),
        (axes[1, 1], angular_prediction, r"(e) Neural angular flux $\psi_w$"),
    ):
        image = axis.pcolormesh(xx, yy, field, shading="auto", cmap="viridis", vmin=0.0, vmax=angular_vmax)
        axis.set_aspect("equal"); axis.set_title(title); fig.colorbar(image, ax=axis, fraction=0.046)
    image = axes[1, 2].pcolormesh(xx, yy, np.abs(angular_prediction - angular_truth), shading="auto", cmap="magma")
    axes[1, 2].set_aspect("equal"); axes[1, 2].set_title("(f) Angular-flux error"); fig.colorbar(image, ax=axes[1, 2], fraction=0.046)
    save_figure(fig, "transport_observations.pdf")

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.35), constrained_layout=True)
    for name, label, colour in (("total", "total", TRUTH_COLOR), ("pde", "PDE", DATA_COLOR), ("inflow", "inflow", ACCENT_COLOR), ("observation", "outgoing data", REC_COLOR), ("sensor", "in-core data", "#7B2CBF")):
        axes[0].semilogy(np.maximum(data[name], 1.0e-16), color=colour, label=label)
    axes[0].set_title("(a) Loss components"); axes[0].set_xlabel("iteration"); axes[0].set_ylabel("empirical loss"); axes[0].legend()
    index = np.flatnonzero(np.isfinite(data["geometry"]))
    axes[1].semilogy(index, data["geometry"][index], color=REC_COLOR, label="geometry RMS")
    axes[1].semilogy(index, data["scalar"][index], color=DATA_COLOR, label="scalar-flux relative $L^2$")
    axes[1].semilogy(index, data["intensity_error"][index], color=ACCENT_COLOR, label="intensity relative error")
    axes[1].set_title("(b) Reconstruction errors"); axes[1].set_xlabel("iteration"); axes[1].set_ylabel("error"); axes[1].legend()
    snapshots = data["snapshots"]
    axes[2].plot(snapshots[:, 0], snapshots[:, 2], "o-", color=REC_COLOR, label=r"$\widehat s_0$"); axes[2].axhline(TRUE_INTENSITY, color=TRUTH_COLOR, linestyle="--", label=r"$s_0^\star$")
    axes[2].set_title("(c) Source intensity"); axes[2].set_xlabel("iteration"); axes[2].set_ylabel(r"$s_0$"); axes[2].legend()
    save_figure(fig, "transport_diagnostics.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=6000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.plot_only:
        plot(args.seed)
    else:
        print(train(args.seed, args.iterations, args.device, not args.no_figures, not args.quiet))


if __name__ == "__main__":
    main()

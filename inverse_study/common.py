"""Shared numerical, geometry, plotting, and result helpers."""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn


ROOT = Path(os.environ.get("INVERSE_STUDY_ROOT", Path(__file__).resolve().parents[1]))
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CHECKPOINTS = RESULTS / "checkpoints"

TRUTH_COLOR = "#111111"
REC_COLOR = "#C43C39"
DATA_COLOR = "#2474A6"
ACCENT_COLOR = "#2A9D68"


def ensure_dirs() -> None:
    for path in (RESULTS, FIGURES, CHECKPOINTS):
        path.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Small automatic-differentiation batches are faster and more reproducible
    # without excessive BLAS thread oversubscription on shared CPU hosts.
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_from_arg(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def configure_plotting() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "figure.dpi": 120,
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
            "axes.grid": False,
            "lines.linewidth": 1.6,
        }
    )


class MLP(nn.Module):
    """Smooth fully connected trial family with Xavier initialisation."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int = 1,
        width: int = 64,
        depth: int = 4,
        activation: type[nn.Module] = nn.Tanh,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        last = in_dim
        for _ in range(depth):
            linear = nn.Linear(last, width)
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.extend([linear, activation()])
            last = width
        output = nn.Linear(last, out_dim)
        nn.init.xavier_normal_(output.weight)
        nn.init.zeros_(output.bias)
        layers.append(output)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def radial_series_np(
    theta: np.ndarray,
    a0: float,
    cos_coeff: np.ndarray,
    sin_coeff: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    k = np.arange(1, len(cos_coeff) + 1, dtype=float)
    angle = theta[..., None] * k
    radius = a0 + np.sum(cos_coeff * np.cos(angle) + sin_coeff * np.sin(angle), axis=-1)
    derivative = np.sum(
        -k * cos_coeff * np.sin(angle) + k * sin_coeff * np.cos(angle), axis=-1
    )
    return radius, derivative


def radial_series_torch(
    theta: torch.Tensor,
    a0: torch.Tensor,
    cos_coeff: torch.Tensor,
    sin_coeff: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    k = torch.arange(
        1, cos_coeff.numel() + 1, device=theta.device, dtype=theta.dtype
    )
    angle = theta[..., None] * k
    radius = a0 + torch.sum(
        cos_coeff * torch.cos(angle) + sin_coeff * torch.sin(angle), dim=-1
    )
    derivative = torch.sum(
        -k * cos_coeff * torch.sin(angle) + k * sin_coeff * torch.cos(angle),
        dim=-1,
    )
    return radius, derivative


def star_level_np(
    x: np.ndarray,
    y: np.ndarray,
    a0: float,
    cos_coeff: np.ndarray,
    sin_coeff: np.ndarray,
) -> np.ndarray:
    theta = np.arctan2(y, x)
    radius, _ = radial_series_np(theta, a0, cos_coeff, sin_coeff)
    return radius - np.sqrt(x * x + y * y)


def star_level_torch(
    x: torch.Tensor,
    y: torch.Tensor,
    a0: torch.Tensor,
    cos_coeff: torch.Tensor,
    sin_coeff: torch.Tensor,
) -> torch.Tensor:
    theta = torch.atan2(y, x)
    radius, _ = radial_series_torch(theta, a0, cos_coeff, sin_coeff)
    return radius - torch.sqrt(x * x + y * y + 1.0e-12)


def smooth_indicator_np(level: np.ndarray, epsilon: float) -> np.ndarray:
    z = np.clip(level / epsilon, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def smooth_indicator_torch(level: torch.Tensor, epsilon: float) -> torch.Tensor:
    return torch.sigmoid(level / epsilon)


def sample_square(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return 2.0 * torch.rand((n, 2), device=device, dtype=dtype) - 1.0


def sample_square_boundary(
    n: int, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Uniformly sample the four sides of [-1,1]^2 and return points/normals."""
    side = torch.randint(0, 4, (n,), device=device)
    s = 2.0 * torch.rand(n, device=device, dtype=dtype) - 1.0
    p = torch.empty((n, 2), device=device, dtype=dtype)
    normal = torch.zeros_like(p)
    p[side == 0] = torch.stack((-torch.ones_like(s[side == 0]), s[side == 0]), dim=1)
    normal[side == 0, 0] = -1.0
    p[side == 1] = torch.stack((torch.ones_like(s[side == 1]), s[side == 1]), dim=1)
    normal[side == 1, 0] = 1.0
    p[side == 2] = torch.stack((s[side == 2], -torch.ones_like(s[side == 2])), dim=1)
    normal[side == 2, 1] = -1.0
    p[side == 3] = torch.stack((s[side == 3], torch.ones_like(s[side == 3])), dim=1)
    normal[side == 3, 1] = 1.0
    return p, normal


def relative_l2(prediction: np.ndarray, truth: np.ndarray) -> float:
    denominator = np.linalg.norm(truth.ravel())
    return float(np.linalg.norm((prediction - truth).ravel()) / max(denominator, 1.0e-15))


def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(values) ** 2)))


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def numpy_dict(history: dict[str, Iterable[float]]) -> dict[str, np.ndarray]:
    return {key: np.asarray(list(values), dtype=float) for key, values in history.items()}


@dataclass
class RunMetadata:
    case: str
    seed: int
    iterations: int
    runtime_seconds: float
    device: str
    dtype: str
    torch_version: str = torch.__version__
    hostname: str = field(
        default_factory=lambda: os.environ.get("INVERSE_STUDY_HOSTNAME", "local")
    )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class Timer:
    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, *_: object) -> None:
        self.elapsed = time.perf_counter() - self.start


def save_figure(fig: plt.Figure, name: str) -> Path:
    ensure_dirs()
    path = FIGURES / name
    fig.savefig(path)
    plt.close(fig)
    return path

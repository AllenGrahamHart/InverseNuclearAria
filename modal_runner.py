"""Modal launcher for the expensive inverse transport experiments.

Examples
--------
uvx modal run modal_runner.py --case transport --seed 0 --iterations 6000
uvx modal run modal_runner.py --case criticality --seed 0 --iterations 2500
"""

from __future__ import annotations

import os
import subprocess

import modal


app = modal.App("inverse-pinn-study")
artifacts = modal.Volume.from_name("inverse-pinn-study-artifacts", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "matplotlib>=3.8",
        "numpy>=1.26",
        "scipy>=1.12",
        "torch>=2.4",
    )
    .add_local_dir("inverse_study", remote_path="/root/inverse_study")
)


@app.function(
    image=image,
    gpu="any",
    cpu=4.0,
    memory=16384,
    timeout=60 * 60 * 6,
    volumes={"/artifacts": artifacts},
)
def run_experiment(case: str, seed: int, iterations: int) -> None:
    if case not in {"transport", "criticality"}:
        raise ValueError(f"Unsupported GPU case: {case}")
    os.environ["INVERSE_STUDY_ROOT"] = "/artifacts"
    os.environ["INVERSE_STUDY_HOSTNAME"] = "modal"
    command = [
        "python",
        "-m",
        f"inverse_study.{case}",
        "--seed",
        str(seed),
        "--iterations",
        str(iterations),
        "--device",
        "cuda",
        "--no-figures",
    ]
    subprocess.run(command, cwd="/root", check=True)
    artifacts.commit()


@app.local_entrypoint()
def main(case: str, seed: int = 0, iterations: int = 0) -> None:
    if iterations <= 0:
        iterations = {"transport": 6000, "criticality": 2500}[case]
    run_experiment.remote(case, seed, iterations)

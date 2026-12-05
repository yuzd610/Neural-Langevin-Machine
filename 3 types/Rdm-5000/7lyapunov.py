#!/usr/bin/env python3
"""Estimate the largest Lyapunov exponent versus training age.

This script reuses exactly the stochastic dynamics in ``1train_RDM_multi.py``
and ``2generate_multi.py``.  For every saved training checkpoint it evolves a
reference orbit and a nearby orbit.  The two members of each pair receive the
same additive Gaussian noise at every time step, and their separation is
renormalized after every Euler--Maruyama step (orbit-separation/Benettin
method).

Default protocol requested for this experiment:

* first 100,000 steps: thermalization and perturbation-direction alignment;
* next 100,000 steps: accumulation of the largest Lyapunov exponent;
* total: 200,000 steps for every training age.

Put this file beside ``config.py``, ``J_final.npy``, ``B_bias.npy``, and the
``checkpoints`` directory, then run

    python 3plot_lle_vs_age.py

The program processes all training ages together as a batch.  By default the
same initial condition and the same noise realization are also used across
different ages (common random numbers), which makes their comparison less
noisy.  Within each orbit pair common noise is always enforced.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# These values must be identical to those used for training/generation.
from config import (  # noqa: E402
    N,
    N_data,
    T,
    b_size,
    delta_t,
    n as n_epochs,
)


@dataclass(frozen=True)
class Checkpoint:
    """A matched J/B checkpoint and its training age."""

    age: int
    j_path: Path
    b_path: Path
    name: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute the stochastic maximum Lyapunov exponent versus "
            "training age using common-noise orbit separation."
        )
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=SCRIPT_DIR,
        help="Directory containing config.py and final model files.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Directory containing J_idx_*_step_*.npy and B_idx_*_step_*.npy.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: MODEL_DIR/lyapunov_results).",
    )
    parser.add_argument(
        "--burn-in",
        type=int,
        default=100_000,
        help="Thermalization/alignment steps (default: 100000).",
    )
    parser.add_argument(
        "--measure-steps",
        type=int,
        default=100_000,
        help="Lyapunov accumulation steps (default: 100000).",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=1.0e-6,
        help="Euclidean norm of the orbit perturbation (default: 1e-6).",
    )
    parser.add_argument("--seed", type=int, default=30)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Computation device (default: CUDA when available).",
    )
    parser.add_argument(
        "--dtype",
        choices=("float64", "float32"),
        default="float64",
        help=(
            "Numerical precision. float64 is recommended for finite orbit "
            "differences of size 1e-6."
        ),
    )
    parser.add_argument(
        "--independent-noise-across-ages",
        action="store_true",
        help=(
            "Use a different noise path for each age. The two orbits at a "
            "given age still always receive identical noise."
        ),
    )
    parser.add_argument(
        "--exclude-final",
        action="store_true",
        help="Do not append J_final.npy/B_bias.npy to checkpoint results.",
    )
    parser.add_argument(
        "--final-age",
        type=int,
        default=None,
        help=(
            "Training age assigned to J_final.npy. By default it is inferred "
            "as n_epochs * ceil(N_data / b_size)."
        ),
    )
    parser.add_argument(
        "--ages",
        type=int,
        nargs="+",
        default=None,
        help="Optional subset of training ages to evaluate.",
    )
    parser.add_argument(
        "--linear-x",
        action="store_true",
        help="Use a linear rather than logarithmic training-age axis.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1_000,
        help="Refresh progress/convergence display every this many steps.",
    )
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable.")
    return torch.device(name)


def infer_final_age() -> int:
    """Infer the final global optimizer-update step used by the training code."""

    updates_per_epoch = math.ceil(N_data / b_size)
    return int(n_epochs * updates_per_epoch)


def discover_checkpoints(
    model_dir: Path,
    checkpoint_dir: Path,
    include_final: bool,
    final_age: int | None,
    selected_ages: Sequence[int] | None,
) -> list[Checkpoint]:
    """Find checkpoint matrices and verify that every J has a matching B."""

    pattern = re.compile(r"^J_idx_(\d+)_step_(\d+)\.npy$")
    found: list[Checkpoint] = []

    if checkpoint_dir.is_dir():
        for j_path in checkpoint_dir.glob("J_idx_*_step_*.npy"):
            match = pattern.match(j_path.name)
            if match is None:
                continue
            age = int(match.group(2))
            b_path = j_path.with_name(j_path.name.replace("J_", "B_", 1))
            if not b_path.is_file():
                warnings.warn(f"Missing bias for {j_path.name}; skipping it.")
                continue
            found.append(
                Checkpoint(
                    age=age,
                    j_path=j_path,
                    b_path=b_path,
                    name=j_path.stem.removeprefix("J_"),
                )
            )

    if include_final:
        j_final = model_dir / "J_final.npy"
        b_final = model_dir / "B_bias.npy"
        if j_final.is_file() and b_final.is_file():
            age = infer_final_age() if final_age is None else final_age
            found.append(
                Checkpoint(
                    age=age,
                    j_path=j_final,
                    b_path=b_final,
                    name="final",
                )
            )
        elif j_final.exists() or b_final.exists():
            warnings.warn(
                "Only one of J_final.npy and B_bias.npy exists; final model skipped."
            )

    if selected_ages is not None:
        selected = set(selected_ages)
        found = [checkpoint for checkpoint in found if checkpoint.age in selected]
        missing = selected.difference(checkpoint.age for checkpoint in found)
        if missing:
            warnings.warn(f"Requested ages not found: {sorted(missing)}")

    # Keep one item per age. Prefer the explicitly saved final model if duplicated.
    by_age: dict[int, Checkpoint] = {}
    for checkpoint in sorted(found, key=lambda item: (item.age, item.name == "final")):
        by_age[checkpoint.age] = checkpoint
    checkpoints = sorted(by_age.values(), key=lambda item: item.age)

    if not checkpoints:
        raise FileNotFoundError(
            "No matched model weights were found. Expected checkpoint pairs like "
            f"{checkpoint_dir / 'J_idx_0_step_201.npy'} and "
            f"{checkpoint_dir / 'B_idx_0_step_201.npy'}, or final files "
            f"{model_dir / 'J_final.npy'} and {model_dir / 'B_bias.npy'}."
        )

    return checkpoints


def load_weights(
    checkpoints: Sequence[Checkpoint],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load all ages as a batch: J=(A,N,N), B=(A,N)."""

    matrices: list[torch.Tensor] = []
    biases: list[torch.Tensor] = []
    for checkpoint in checkpoints:
        j_array = np.load(checkpoint.j_path, allow_pickle=False)
        b_array = np.load(checkpoint.b_path, allow_pickle=False)
        b_array = np.asarray(b_array).reshape(-1)

        if j_array.shape != (N, N):
            raise ValueError(
                f"{checkpoint.j_path} has shape {j_array.shape}; expected {(N, N)}."
            )
        if b_array.shape != (N,):
            raise ValueError(
                f"{checkpoint.b_path} has shape {b_array.shape}; expected {(N,)}."
            )
        if not np.isfinite(j_array).all() or not np.isfinite(b_array).all():
            raise ValueError(f"Non-finite weight found at age {checkpoint.age}.")

        matrices.append(torch.as_tensor(j_array, dtype=dtype, device=device))
        biases.append(torch.as_tensor(b_array, dtype=dtype, device=device))

    return torch.stack(matrices), torch.stack(biases)


def deterministic_em_part(
    states: torch.Tensor,
    j_batch: torch.Tensor,
    jt_batch: torch.Tensor,
    b_batch: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    """The noise-free part of the exact Euler--Maruyama training update.

    ``states`` has shape (number_of_ages, N, 2), where the last axis contains
    the reference and perturbed orbit.
    """

    tanh_states = torch.tanh(states)
    h = torch.bmm(j_batch, tanh_states)
    delta_h = h - states + b_batch.unsqueeze(-1)
    delta_j = torch.bmm(jt_batch, delta_h)
    phi_prime = 1.0 - tanh_states.square()

    return (
        (1.0 - dt) * states
        + dt * (h + b_batch.unsqueeze(-1))
        - dt * phi_prime * delta_j
    )


@torch.inference_mode()
def estimate_lle_all_ages(
    j_batch: torch.Tensor,
    b_batch: torch.Tensor,
    dt: float,
    temperature: float,
    epsilon: float,
    burn_in: int,
    measure_steps: int,
    seed: int,
    independent_noise_across_ages: bool,
    progress_every: int,
) -> np.ndarray:
    """Estimate one common-noise largest Lyapunov exponent per age."""

    if dt <= 0.0:
        raise ValueError("delta_t must be positive.")
    if temperature < 0.0:
        raise ValueError("T must be non-negative.")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive.")
    if burn_in < 0 or measure_steps <= 0:
        raise ValueError("burn_in must be >= 0 and measure_steps must be > 0.")

    number_of_ages, state_size, _ = j_batch.shape
    device = j_batch.device
    dtype = j_batch.dtype
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    # Common initial state and direction across ages improve age-to-age comparison.
    reference0 = torch.randn(
        (1, state_size), generator=generator, device=device, dtype=dtype
    ).expand(number_of_ages, -1).clone()
    direction0 = torch.randn(
        (1, state_size), generator=generator, device=device, dtype=dtype
    )
    direction0 /= torch.linalg.vector_norm(direction0, dim=1, keepdim=True)
    direction0 = direction0.expand(number_of_ages, -1).clone()
    perturbed0 = reference0 + epsilon * direction0
    states = torch.stack((reference0, perturbed0), dim=-1)

    jt_batch = j_batch.transpose(1, 2).contiguous()
    noise_scale = math.sqrt(2.0 * temperature * dt)
    log_growth_sum = torch.zeros(number_of_ages, device=device, dtype=dtype)
    total_steps = burn_in + measure_steps
    tiny = torch.finfo(dtype).tiny

    progress = tqdm(total=total_steps, desc="Common-noise orbit separation")
    last_progress_step = 0

    for step in range(total_steps):
        deterministic_next = deterministic_em_part(
            states, j_batch, jt_batch, b_batch, dt
        )

        # IMPORTANT: one noise vector is shared by the two members of every
        # orbit pair. Calling randn separately for the two orbits would measure
        # noise mismatch, not the random-dynamical-system Lyapunov exponent.
        noise_age_dim = number_of_ages if independent_noise_across_ages else 1
        common_noise = noise_scale * torch.randn(
            (noise_age_dim, state_size),
            generator=generator,
            device=device,
            dtype=dtype,
        )
        if noise_age_dim == 1:
            common_noise = common_noise.expand(number_of_ages, -1)

        # Construct the second orbit from exactly the same noisy reference.
        # This makes cancellation of additive common noise explicit even in
        # finite-precision arithmetic.
        reference_next = deterministic_next[:, :, 0] + common_noise
        difference_next = deterministic_next[:, :, 1] - deterministic_next[:, :, 0]
        perturbed_next = reference_next + difference_next

        distance = torch.linalg.vector_norm(difference_next, dim=1)
        safe_distance = torch.clamp(distance, min=tiny)

        if step >= burn_in:
            log_growth_sum += torch.log(safe_distance / epsilon)

        # Benettin rescaling after every time step; keep the evolved direction.
        unit_direction = difference_next / safe_distance.unsqueeze(1)
        perturbed_next = reference_next + epsilon * unit_direction
        states = torch.stack((reference_next, perturbed_next), dim=-1)

        completed = step + 1
        update_progress = (
            completed == total_steps
            or completed - last_progress_step >= max(1, progress_every)
        )
        if update_progress:
            if not torch.isfinite(states).all().item():
                raise FloatingPointError(
                    f"A non-finite state appeared at simulation step {completed}."
                )
            if not torch.isfinite(distance).all().item() or (distance <= 0).any().item():
                raise FloatingPointError(
                    "Orbit separation became zero or non-finite. Use float64 "
                    "and/or increase --epsilon."
                )

            progress.update(completed - last_progress_step)
            last_progress_step = completed
            measured = max(0, completed - burn_in)
            if measured > 0:
                running_lle = log_growth_sum / (measured * dt)
                progress.set_postfix(
                    lle_min=f"{running_lle.min().item():.4g}",
                    lle_max=f"{running_lle.max().item():.4g}",
                )

    progress.close()
    lle = log_growth_sum / (measure_steps * dt)
    return lle.detach().cpu().numpy()


def save_results(
    output_dir: Path,
    checkpoints: Sequence[Checkpoint],
    lle: np.ndarray,
    args: argparse.Namespace,
) -> tuple[Path, Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    ages = np.asarray([checkpoint.age for checkpoint in checkpoints], dtype=np.int64)
    names = np.asarray([checkpoint.name for checkpoint in checkpoints], dtype=str)

    csv_path = output_dir / "max_lyapunov_vs_training_age.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("training_age", "max_lyapunov", "checkpoint"))
        for checkpoint, exponent in zip(checkpoints, lle):
            writer.writerow((checkpoint.age, f"{float(exponent):.16g}", checkpoint.name))

    npz_path = output_dir / "max_lyapunov_vs_training_age.npz"
    np.savez(
        npz_path,
        training_age=ages,
        max_lyapunov=np.asarray(lle, dtype=np.float64),
        checkpoint=names,
        delta_t=float(delta_t),
        temperature=float(T),
        epsilon=float(args.epsilon),
        burn_in=int(args.burn_in),
        measure_steps=int(args.measure_steps),
        seed=int(args.seed),
        common_noise_across_ages=not args.independent_noise_across_ages,
    )

    figure, axis = plt.subplots(figsize=(8.2, 5.6))
    axis.plot(
        ages,
        lle,
        color="#C62828",
        marker="o",
        markersize=6,
        linewidth=2.2,
        label=r"$\lambda_{\max}$",
    )
    axis.axhline(0.0, color="black", linestyle="--", linewidth=1.3, alpha=0.75)
    if not args.linear_x and np.all(ages > 0):
        axis.set_xscale("log")
    axis.set_xlabel(r"$t_{\mathrm{age}}$ ", fontsize=20)
    axis.set_ylabel(r" $\lambda_{\max}$", fontsize=20)
  
    axis.grid(True, which="both", linestyle=":", linewidth=2, alpha=0.55)
    axis.tick_params(axis="both", labelsize=20)
    figure.tight_layout()

    png_path = output_dir / "max_lyapunov_vs_training_age.png"
    pdf_path = output_dir / "max_lyapunov_vs_training_age.pdf"
    figure.savefig(png_path, dpi=300, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    plt.close(figure)
    return csv_path, npz_path, png_path, pdf_path


def main() -> None:
    args = parse_args()
    args.model_dir = args.model_dir.expanduser().resolve()
    checkpoint_dir = (
        args.checkpoint_dir.expanduser().resolve()
        if args.checkpoint_dir is not None
        else args.model_dir / "checkpoints"
    )
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else args.model_dir / "lyapunov_results"
    )

    device = resolve_device(args.device)
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    if dtype == torch.float32 and args.epsilon < 1.0e-4:
        warnings.warn(
            "float32 with epsilon < 1e-4 can lose the orbit difference by "
            "roundoff. Prefer the default float64 or increase epsilon."
        )

    checkpoints = discover_checkpoints(
        model_dir=args.model_dir,
        checkpoint_dir=checkpoint_dir,
        include_final=not args.exclude_final,
        final_age=args.final_age,
        selected_ages=args.ages,
    )

    print(f"Device: {device}; dtype: {args.dtype}")
    print(f"delta_t={delta_t}, T={T}, N={N}, epsilon={args.epsilon}")
    print(
        f"Protocol: {args.burn_in} burn-in + {args.measure_steps} measurement "
        f"= {args.burn_in + args.measure_steps} steps per age"
    )
    print("Training ages:", [checkpoint.age for checkpoint in checkpoints])
    print(
        "Noise: identical within each orbit pair; "
        + (
            "independent across ages"
            if args.independent_noise_across_ages
            else "also common across ages"
        )
    )

    j_batch, b_batch = load_weights(checkpoints, device=device, dtype=dtype)
    start = time.perf_counter()
    lle = estimate_lle_all_ages(
        j_batch=j_batch,
        b_batch=b_batch,
        dt=float(delta_t),
        temperature=float(T),
        epsilon=float(args.epsilon),
        burn_in=int(args.burn_in),
        measure_steps=int(args.measure_steps),
        seed=int(args.seed),
        independent_noise_across_ages=args.independent_noise_across_ages,
        progress_every=int(args.progress_every),
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start

    print("\nMaximum Lyapunov exponent by training age")
    print("-" * 48)
    for checkpoint, exponent in zip(checkpoints, lle):
        print(f"age={checkpoint.age:>8d}  lambda_max={exponent: .10e}")
    print(f"Elapsed simulation time: {elapsed:.1f} s")

    paths = save_results(output_dir, checkpoints, lle, args)
    print("\nSaved results:")
    for path in paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()

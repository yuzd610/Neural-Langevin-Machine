import glob
import os
import re

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from config import N


# ==============================================================================
# 1. Parse and Sort Model Trajectory Checkpoints
# ==============================================================================
traj_dir = "generated_trajectories_rho"
traj_files = sorted(glob.glob(os.path.join(traj_dir, "traj_*.npy")))

if not traj_files:
    raise FileNotFoundError(
        f"No trajectory files found in '{traj_dir}'! "
        "Please ensure 'ρ-t-generate_multi.py' has finished."
    )

parsed_files = []

for f in traj_files:
    match = re.search(r"step_(\d+)", os.path.basename(f))

    if match:
        parsed_files.append((int(match.group(1)), f))

# Sort all models according to training age t_age
parsed_files.sort(key=lambda x: x[0])


# ==============================================================================
# 2. Compute Time-Autocorrelation rho_m(Delta t)
#    using the Terminal Ensemble Mean
# ==============================================================================
all_results = []

# Burn-in threshold B
burn_in_target = 10000

print("\n" + "=" * 75)
print(
    "Calculating rho_m(Delta t) using Terminal Ensemble Mean "
    f"at t_final (Burn-in = {burn_in_target})..."
)
print("=" * 75)


for step_val, f_path in tqdm(
    parsed_files,
    desc="Processing Checkpoints",
):
    # --------------------------------------------------------------------------
    # Load saved trajectories
    # --------------------------------------------------------------------------
    data = np.load(f_path, allow_pickle=True).item()

    # Shape: (num_saved_steps,)
    time_steps = np.array(data["steps"])

    # Shape: (num_saved_steps, N, num_trajectories)
    trajectories = data["trajectories"]

    # --------------------------------------------------------------------------
    # 1. Locate the burn-in reference point
    # --------------------------------------------------------------------------
    idx_burnin = np.argmin(
        np.abs(time_steps - burn_in_target)
    )

    ref_step = time_steps[idx_burnin]

    # --------------------------------------------------------------------------
    # 2. Select all saved states beginning at the burn-in point
    # --------------------------------------------------------------------------
    eval_steps = time_steps[idx_burnin:]

    # Shape:
    # (num_evaluation_steps, N, num_trajectories)
    eval_trajectories = trajectories[idx_burnin:]

    # --------------------------------------------------------------------------
    # 3. Compute lag time
    #
    # Delta t = t_G - reference step
    # --------------------------------------------------------------------------
    delta_t = eval_steps - ref_step

    # --------------------------------------------------------------------------
    # 4. Estimate the terminal mean magnetization
    #
    # trajectories[-1] has shape:
    # (N, num_trajectories)
    #
    # Average over trajectories while preserving the unit index i.
    # Resulting shape:
    # (N,)
    # --------------------------------------------------------------------------
    m_bar_final = np.mean(
        trajectories[-1],
        axis=1,
    )

    # --------------------------------------------------------------------------
    # 5. Compute centered fluctuations
    #
    # Delta s_i^(r)(t) = s_i^(r)(t) - m_bar_i
    # --------------------------------------------------------------------------
    m_centered = (
        eval_trajectories
        - m_bar_final[None, :, None]
    )

    # --------------------------------------------------------------------------
    # 6. Reference fluctuation at Delta t = 0
    #
    # Shape:
    # (1, N, num_trajectories)
    # --------------------------------------------------------------------------
    m_ref = m_centered[0:1, :, :]

    # --------------------------------------------------------------------------
    # 7. Connected time correlation
    #
    # The multiplication is performed for every unit i and every
    # trajectory r before averaging:
    #
    # C_m(t) =
    #     mean_{i,r}[
    #         Delta s_i^(r)(t) Delta s_i^(r)(0)
    #     ]
    #
    # axis=1 averages over units.
    # axis=2 averages over trajectories.
    # --------------------------------------------------------------------------
    C_m = np.mean(
        m_centered * m_ref,
        axis=(1, 2),
    )

    # --------------------------------------------------------------------------
    # 8. Normalize by C_m(0)
    #
    # rho_m(t) = C_m(t) / C_m(0)
    # --------------------------------------------------------------------------
    rho_m = C_m / C_m[0]

    # Explicitly impose the pseudocode condition rho_m(0) = 1
    rho_m[0] = 1.0

    print(
        f"  [Model tage={step_val:6d}] "
        f"rho(0)={rho_m[0]:.4f} | "
        f"rho(t_max)={rho_m[-1]:.4f}"
    )

    all_results.append(
        {
            "step_val": step_val,
            "ref_step": ref_step,
            "delta_t": delta_t,
            "rho_m": rho_m,
        }
    )


# ==============================================================================
# 3. Plot Time-Autocorrelation Curves
# ==============================================================================
plt.figure(figsize=(10, 7))

num_models = len(all_results)

colors = cm.coolwarm_r(
    np.linspace(0.0, 1.0, num_models)
)


for idx, res in enumerate(all_results):
    # --------------------------------------------------------------------------
    # The t = 0 point is retained in rho_m for normalization and storage,
    # but it must not be plotted on a logarithmic horizontal axis.
    # --------------------------------------------------------------------------
    positive_lag = res["delta_t"] > 0

    plt.plot(
        res["delta_t"][positive_lag],
        res["rho_m"][positive_lag],
        marker="o",
        markersize=4.5,
        linewidth=2.0,
        color=colors[idx],
        label=f"{res['step_val']}",
    )


# Horizontal reference line at rho_m = 0
plt.axhline(
    y=0.0,
    color="gray",
    linestyle="--",
    linewidth=1.5,
    alpha=0.8,
)


# Logarithmic horizontal coordinate
plt.xscale("log")
plt.xlim(1, 1e5)

# No fixed y-axis limits:
# Matplotlib will determine the range from the actual rho_m values.

plt.xlabel(
    r"$t_G$ [Langevin steps]",
    fontsize=24,
)

plt.ylabel(
    r"$\rho_m(t)$",
    fontsize=24,
)

plt.xticks(fontsize=21)
plt.yticks(fontsize=21)

plt.grid(
    True,
    which="both",
    linestyle="--",
    alpha=0.4,
)


# Legend settings
plt.legend(
    title=r"$t_{\mathrm{age}}$ [updates]",
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    fontsize=18,
    title_fontsize=21,
    frameon=True,
)


plt.tight_layout()

plt.savefig(
    "figure3A_mixing_time_final_mean.pdf",
    dpi=300,
    bbox_inches="tight",
)

plt.savefig(
    "figure3A_mixing_time_final_mean.png",
    dpi=300,
    bbox_inches="tight",
)

print(
    "\n--> Figure successfully saved to "
    "'figure3A_mixing_time_final_mean.pdf' and "
    "'figure3A_mixing_time_final_mean.png'!"
)

plt.show()
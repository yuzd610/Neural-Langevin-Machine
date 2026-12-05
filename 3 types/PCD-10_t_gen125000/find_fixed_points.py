import os
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

# Import hyperparameters from config.py
try:
    from config import energy_tol
except ImportError:
    energy_tol = 1e-4  # Default energy threshold: 0.0001

from config import N, M, adam_lr, dedup_tol, fp_tol, max_steps

# Prioritize GPU acceleration with double precision (float64) for numerical stability
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
dtype = torch.float64
print(
    f'Using device: {device}, Precision: {dtype}, Energy Tolerance:'
    f' {energy_tol}'
)


def set_seed(seed=29):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


set_seed(29)


def phi_prime(x):
    """Derivative of the activation function phi(x) = tanh(x): 1 - tanh^2(x)."""
    return 1.0 - torch.tanh(x) ** 2


def energy(x, J, B_bias):
    """Energy function: E(x) = 1/2 sum_i (-x_i + b_i + sum_j J_ij phi(x_j))^2

    Args:
        x: State tensor of shape (N, M)
        J: Synaptic coupling matrix of shape (N, N)
        B_bias: Bias vector of shape (N,)
    Returns:
        Tensor of shape (M,) representing energy for each sample
    """
    phi = torch.tanh(x)
    h = J @ phi
    delta_h = h - x + B_bias.unsqueeze(1)
    return 0.5 * torch.sum(delta_h**2, dim=0)


def force(x, J, B_bias):
    """Deterministic velocity field (force): F(x) = -grad_x E(x)

    Includes the Onsager reaction term.
    Args:
        x: State tensor of shape (N, M)
        J: Synaptic coupling matrix of shape (N, N)
        B_bias: Bias vector of shape (N,)
    Returns:
        Tensor of shape (N, M) representing force vectors
    """
    phi = torch.tanh(x)
    h = J @ phi
    delta_h = h - x + B_bias.unsqueeze(1)
    delta_J = J.T @ delta_h
    return delta_h - phi_prime(x) * delta_J


def deduplicate_fixed_points_spatial(points, tol=dedup_tol):
    """Spatial deduplication algorithm:

    Merges points if ||x1 - x2|| < tol; retains as distinct if ||x1 - x2|| >=
    tol.
    """
    if points.shape[1] == 0:
        return torch.empty(
            (points.shape[0], 0), dtype=points.dtype, device=points.device
        )

    points_t = points.T  # Shape: (K, N)
    distinct = []

    for p in points_t:
        if len(distinct) == 0:
            distinct.append(p)
        else:
            stack = torch.stack(distinct)  # Shape: (D, N)
            dists = torch.norm(stack - p.unsqueeze(0), dim=1)
            if (dists >= tol).all():
                distinct.append(p)

    return torch.stack(distinct, dim=1)


def deduplicate_fixed_points_by_energy(points, energies, tol=energy_tol):
    """Energy-based deduplication algorithm:

    Groups points if |E(x1) - E(x2)| < tol. Sorts points in ascending order of
    energy and extracts representative fixed points for each distinct energy
    basin.

    Args:
        points: Tensor of shape (N, K)
        energies: Tensor of shape (K,)
        tol: Energy difference threshold (default: 0.0001)
    Returns:
        distinct_points: Tensor of shape (N, D)
        distinct_energies: Tensor of shape (D,)
        cluster_counts: List of integers representing cluster population
    """
    if points.shape[1] == 0:
        return (
            torch.empty(
                (points.shape[0], 0), dtype=points.dtype, device=points.device
            ),
            torch.empty(0, dtype=energies.dtype, device=energies.device),
            [],
        )

    # Sort converged points by energy in ascending order
    sorted_indices = torch.argsort(energies)
    sorted_points = points[:, sorted_indices]
    sorted_energies = energies[sorted_indices]

    distinct_pts = []
    distinct_engs = []
    cluster_counts = []

    current_rep_pt = sorted_points[:, 0]
    current_rep_eng = sorted_energies[0]
    current_count = 1

    for i in range(1, sorted_energies.shape[0]):
        eng = sorted_energies[i]
        pt = sorted_points[:, i]

        # Group if energy difference is within tolerance
        if torch.abs(eng - current_rep_eng) < tol:
            current_count += 1
        else:
            distinct_pts.append(current_rep_pt)
            distinct_engs.append(current_rep_eng)
            cluster_counts.append(current_count)

            current_rep_pt = pt
            current_rep_eng = eng
            current_count = 1

    distinct_pts.append(current_rep_pt)
    distinct_engs.append(current_rep_eng)
    cluster_counts.append(current_count)

    return (
        torch.stack(distinct_pts, dim=1),
        torch.stack(distinct_engs),
        cluster_counts,
    )


def visualize_fixed_points(
    points,
    output_dir,
    filename='fixed_points_step_4852.pdf',
    title_prefix='FP',
    energies=None,
):
    """Decode synaptic currents x to [0, 1] pixel space and save as 28x28 MNIST images in vector PDF format.

    Optionally annotates each image with its exact energy value.
    """
    num_pts = points.shape[1]
    if num_pts == 0:
        return

    display_pts = min(num_pts, 20)
    imgs = (
        torch.tanh(points[:, :display_pts]).detach().cpu().numpy() + 1.0
    ) / 2.0

    cols = min(display_pts, 10)
    rows = (display_pts + cols - 1) // cols

    plt.figure(figsize=(2.2 * cols, 2.4 * rows))
    for i in range(display_pts):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(imgs[:, i].reshape(28, 28), cmap='gray')
        plt.axis('off')
        if energies is not None:
            plt.title(
                f'{title_prefix} {i + 1}\nE: {energies[i].item():.4f}',
                fontsize=11,
            )
        else:
            plt.title(f'{title_prefix} {i + 1}', fontsize=12)
    plt.tight_layout()

    plot_path = os.path.join(output_dir, filename)
    plt.savefig(plot_path, format='pdf', bbox_inches='tight')
    plt.close()
    print(f'Saved visualization (PDF) -> {plot_path}')


def plot_energy_trajectories(steps, energies, output_dir):
    """Plot the full energy evolution of 6 sample trajectories over time.

    Configured with axis labels, legend, and balanced font sizes (no title).
    """
    energies = np.array(energies)  # Shape: (T, 6)
    if len(energies) == 0:
        return

    plt.figure(figsize=(10, 6.5))
    colors = [
        '#1f77b4',
        '#ff7f0e',
        '#2ca02c',
        '#d62728',
        '#9467bd',
        '#8c564b',
    ]

    num_curves = min(6, energies.shape[1])
    for i in range(num_curves):
        plt.plot(
            steps,
            energies[:, i],
            color=colors[i],
            linewidth=2.5,
            label=f'Trajectory {i + 1}',
        )

    # Axis labels (Font size 24)
    plt.xlabel('$t$', fontsize=24, labelpad=12)
    plt.ylabel('$E(x)$', fontsize=24, labelpad=12)
    plt.yscale('log')

    # Disable scientific notation and offset on the time axis
    ax = plt.gca()
    ax.ticklabel_format(axis='x', style='plain', useOffset=False)

    # Tick label size (20)
    plt.tick_params(axis='both', which='major', labelsize=20)

    # Legend (16)
    plt.legend(fontsize=16, loc='upper right', frameon=True, shadow=False)

    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()

    traj_plot_path = os.path.join(
        output_dir, 'energy_trajectories_step_4852.pdf'
    )
    plt.savefig(traj_plot_path, format='pdf', bbox_inches='tight')
    plt.close()
    print(f'Saved full energy trajectory plot (PDF) -> {traj_plot_path}')


def plot_energy_trajectories_last_steps(
    steps, energies, output_dir, last_k=1000
):
    """Plot the energy evolution of 6 sample trajectories for the last K steps.

    Clean layout: Title, axis labels, and legend are removed.
    Tick label size is set to 29.
    """
    steps = np.array(steps)
    energies = np.array(energies)  # Shape: (T, 6)
    if len(energies) == 0:
        return

    # Filter for the last K steps
    final_step = steps[-1]
    cutoff_step = max(0, final_step - last_k)
    mask = steps >= cutoff_step

    tail_steps = steps[mask]
    tail_energies = energies[mask]

    plt.figure(figsize=(10, 6.5))
    colors = [
        '#1f77b4',
        '#ff7f0e',
        '#2ca02c',
        '#d62728',
        '#9467bd',
        '#8c564b',
    ]

    num_curves = min(6, tail_energies.shape[1])
    for i in range(num_curves):
        plt.plot(
            tail_steps,
            tail_energies[:, i],
            color=colors[i],
            linewidth=2.5,
        )

    # Disable scientific notation and offset on both axes
    ax = plt.gca()
    ax.ticklabel_format(style='plain', useOffset=False)

    # Large tick label size (29) without title, axis labels, or legend
    plt.tick_params(axis='both', which='major', labelsize=29)

    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()

    tail_plot_path = os.path.join(
        output_dir, f'energy_trajectories_last_{last_k}_step_4852.pdf'
    )
    plt.savefig(tail_plot_path, format='pdf', bbox_inches='tight')
    plt.close()
    print(
        f'Saved last {last_k} steps energy trajectory plot (PDF) ->'
        f' {tail_plot_path}'
    )


def plot_trajectory_distance_matrix(final_points, output_dir, track_indices=[0, 1, 2, 3, 4, 5]):
    """Compute and plot the 6x6 pairwise Euclidean distance matrix between sample trajectories.
    
    All font sizes scaled by 1.3x.
    """
    pts = final_points[:, track_indices].detach()  # Shape: (N, 6)
    # Compute pairwise Euclidean distance matrix: (6, 6)
    dist_matrix = torch.cdist(pts.T, pts.T).cpu().numpy()

    plt.figure(figsize=(8.5, 7.0))
    im = plt.imshow(dist_matrix, cmap='viridis', origin='upper')

    # Add colorbar (Tick font size: 16 * 1.3 = 20.8 -> 21)
    cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=21)

    # Set tick labels (Font size: 16 * 1.3 = 20.8 -> 21)
    labels = [f'Traj {i + 1}' for i in range(len(track_indices))]
    plt.xticks(np.arange(len(track_indices)), labels, fontsize=21)
    plt.yticks(np.arange(len(track_indices)), labels, fontsize=21)

    # Annotate distance values in each cell (Font size: 15 * 1.3 = 19.5 -> 20)
    for i in range(len(track_indices)):
        for j in range(len(track_indices)):
            val = dist_matrix[i, j]
            # Use white text on darker cells and black text on brighter cells
            color = "white" if val < dist_matrix.max() * 0.55 else "black"
            plt.text(j, i, f'{val:.2f}', ha='center', va='center', color=color, fontsize=20, weight='bold')

    plt.tight_layout()
    dist_plot_path = os.path.join(output_dir, 'trajectory_distance_matrix_step_4852.pdf')
    plt.savefig(dist_plot_path, format='pdf', bbox_inches='tight')
    plt.close()
    print(f'Saved 6x6 Euclidean distance matrix plot (PDF) -> {dist_plot_path}')


def main():
    # 1. Load weights from Step 4852 (Idx 6)
    checkpoint_dir = 'checkpoints'
    j_path = os.path.join(checkpoint_dir, 'J_idx_6_step_4852.npy')
    b_path = os.path.join(checkpoint_dir, 'B_idx_6_step_4852.npy')

    if not os.path.exists(j_path) or not os.path.exists(b_path):
        raise FileNotFoundError(f'Checkpoint not found: {j_path} or {b_path}')

    print(f'\n---> Loading checkpoint: Step 4852 (Idx 6)')
    J = torch.from_numpy(np.load(j_path)).to(device=device, dtype=dtype)
    B_bias = torch.from_numpy(np.load(b_path)).to(device=device, dtype=dtype)
    J.fill_diagonal_(0)

    # 2. Gaussian initialization: x_i ~ N(0, 1^2), shape: (N, M)
    x_init = torch.randn(N, M, device=device, dtype=dtype)
    x = torch.nn.Parameter(x_init.clone())

    # Optimize states x using Adam to locate local energy minima (fixed points)
    optimizer = torch.optim.Adam([x], lr=adam_lr)

    # Tracking structures
    converged = torch.zeros(M, dtype=torch.bool, device=device)
    fixed_vals = torch.zeros((N, M), device=device, dtype=dtype)
    converged_step = torch.full((M,), -1, dtype=torch.long, device=device)

    # History logs for the first 6 sample trajectories
    track_indices = [0, 1, 2, 3, 4, 5]
    recorded_steps = []
    recorded_energies = []

    print(f'---> Initialized {M} points with x_i ~ N(0, 1^2)')
    print(f'---> Convergence threshold: ||F|| < {fp_tol}')
    print(
        f'---> Max steps: {max_steps}, Adam lr: {adam_lr}, Energy Tol:'
        f' {energy_tol}\n'
    )

    pbar = tqdm(range(max_steps), desc='Optimizing Energy')
    for step in pbar:
        active_mask = ~converged

        # Compute energy
        E = energy(x, J, B_bias)

        # Log energy of 6 sample trajectories periodically
        if step % 20 == 0 or step == max_steps - 1 or not active_mask.any():
            recorded_steps.append(step)
            recorded_energies.append(E[track_indices].detach().cpu().numpy())

        if not active_mask.any():
            print(f'\nAll {M} initial points converged at step {step}!')
            break

        # Gradient descent on active (unconverged) points only
        optimizer.zero_grad()
        loss = E[active_mask].sum()
        loss.backward()
        optimizer.step()

        # Freeze converged points and reset Adam momentum
        with torch.no_grad():
            if converged.any():
                x.data[:, converged] = fixed_vals[:, converged]
                state = optimizer.state.get(x, None)
                if state is not None and 'exp_avg' in state:
                    state['exp_avg'][:, converged] = 0.0
                    state['exp_avg_sq'][:, converged] = 0.0

            # Velocity field norm ||F||
            F = force(x, J, B_bias)
            F_norm = torch.norm(F, dim=0)

            # Check convergence
            newly_converged = active_mask & (F_norm < fp_tol)
            if newly_converged.any():
                fixed_vals[:, newly_converged] = x.data[
                    :, newly_converged
                ].clone()
                converged_step[newly_converged] = step
                converged |= newly_converged

        if step % 50 == 0 or newly_converged.any():
            pbar.set_postfix({
                'converged': f'{converged.sum().item()}/{M}',
                'min|F|': f'{F_norm.min().item():.2e}',
                'max|F|': f'{F_norm.max().item():.2e}',
                'mean_E': f'{E.mean().item():.2e}',
            })

    # 3. Output directory setup
    output_dir = 'fixed_points'
    os.makedirs(output_dir, exist_ok=True)

    # 4. Generate and save the trajectory plots (PDF)
    print('\n' + '=' * 50)
    print('Generating Plots...')
    # Full history trajectory plot (No Title)
    plot_energy_trajectories(recorded_steps, recorded_energies, output_dir)
    # Last 1000 steps zoomed-in plot
    plot_energy_trajectories_last_steps(
        recorded_steps, recorded_energies, output_dir, last_k=1000
    )
    # 6x6 pairwise Euclidean distance matrix plot (1.3x Font Size)
    final_tracked_pts = torch.where(converged[track_indices].unsqueeze(0), fixed_vals[:, track_indices], x.data[:, track_indices])
    plot_trajectory_distance_matrix(final_tracked_pts, output_dir, track_indices=list(range(len(track_indices))))

    # 5. Summarize, deduplicate (by energy & spatial distance), and save fixed points
    n_converged = converged.sum().item()
    print(f'\nSearch Completed:')
    print(f'  Total Initial Points : {M}')
    print(f'  Converged Points     : {n_converged}/{M}')

    if n_converged > 0:
        candidate_points = fixed_vals[:, converged]
        candidate_energies = energy(candidate_points, J, B_bias)

        # --- A. Energy-based Deduplication (|E1 - E2| < energy_tol) ---
        distinct_points_e, distinct_energies, cluster_counts = (
            deduplicate_fixed_points_by_energy(
                candidate_points, candidate_energies, tol=energy_tol
            )
        )
        n_distinct_e = distinct_points_e.shape[1]

        print(f'\n[Energy-based Clustering]')
        print(f'  Energy Tolerance     : {energy_tol}')
        print(f'  ★ Distinct Energy Levels (FPs): {n_distinct_e} ★')
        for idx, (eng_val, count) in enumerate(
            zip(distinct_energies[:10], cluster_counts[:10])
        ):
            print(
                f'    Level {idx + 1:02d}: Energy = {eng_val.item():.6f},'
                f' Multiplicity = {count}'
            )
        if n_distinct_e > 10:
            print(f'    ... and {n_distinct_e - 10} more levels.')

        # Save energy-partitioned results
        out_energy_pts_path = os.path.join(
            output_dir, 'distinct_fixed_points_energy_step_4852.npy'
        )
        out_energy_vals_path = os.path.join(
            output_dir, 'distinct_energies_step_4852.npy'
        )
        np.save(out_energy_pts_path, distinct_points_e.cpu().numpy())
        np.save(out_energy_vals_path, distinct_energies.cpu().numpy())

        # Visualize distinct fixed points with annotated energy values
        visualize_fixed_points(
            distinct_points_e,
            output_dir,
            filename='fixed_points_by_energy_step_4852.pdf',
            title_prefix='FP',
            energies=distinct_energies,
        )

        # --- B. Spatial Deduplication (Euclidean distance ||x1 - x2|| >= dedup_tol) ---
        distinct_points_s = deduplicate_fixed_points_spatial(
            candidate_points, tol=dedup_tol
        )
        n_distinct_s = distinct_points_s.shape[1]
        print(f'\n[Spatial Clustering]')
        print(f'  Spatial Tolerance    : {dedup_tol}')
        print(f'  ★ Distinct Spatial Points: {n_distinct_s} ★')

        out_spatial_pts_path = os.path.join(
            output_dir, 'distinct_fixed_points_spatial_step_4852.npy'
        )
        np.save(out_spatial_pts_path, distinct_points_s.cpu().numpy())

        # Save all raw converged points
        out_all_path = os.path.join(output_dir, 'all_converged_step_4852.npy')
        np.save(out_all_path, candidate_points.cpu().numpy())

    else:
        print(f'Notice: ||F|| did not drop below {fp_tol} within max_steps.')
        print('Visualizing final states for diagnostic inspection...')
        visualize_fixed_points(
            x.data,
            output_dir,
            filename='final_states_step_4852.pdf',
            title_prefix='State',
        )

    print('=' * 50)


if __name__ == '__main__':
    main()

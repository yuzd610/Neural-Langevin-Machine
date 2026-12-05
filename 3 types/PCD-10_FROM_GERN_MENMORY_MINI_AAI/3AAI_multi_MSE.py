from collections import defaultdict
from functools import partial

import numpy as np
import torch

from experiment_utils import (
    GENERATION_STEP,
    TRAJECTORY_DIR,
    find_run_files,
    load_mnist_images,
    normalize_images,
    run_jobs,
)


@torch.inference_mode()
def compute_AAI_full(real_data, gen_data, block_rows=1024):
    """Compute nearest-neighbor AAI and both class accuracies."""
    num_real = len(real_data)
    combined = torch.cat((real_data, gen_data), dim=0)
    nearest = torch.empty(len(combined), dtype=torch.long, device=combined.device)

    # Keep the full search space and its original ordering while bounding GPU memory.
    for start in range(0, len(combined), block_rows):
        stop = min(start + block_rows, len(combined))
        distances = torch.cdist(combined[start:stop], combined, p=2)
        rows = torch.arange(stop - start, device=combined.device)
        distances[rows, start + rows] = torch.inf
        nearest[start:stop] = distances.argmin(dim=1)

    acc_S = (nearest[:num_real] < num_real).float().mean().item()
    acc_T = (nearest[num_real:] >= num_real).float().mean().item()
    aai_error = 0.5 * ((acc_S - 0.5) ** 2 + (acc_T - 0.5) ** 2)
    return aai_error, acc_S, acc_T


def evaluate_trajectory(job, real_images):
    checkpoint, path = job
    data = np.load(path, allow_pickle=True).item()
    steps = list(data['steps'])
    if GENERATION_STEP not in steps:
        print(f'Skipping {path} because it has no snapshot at step {GENERATION_STEP}.', flush=True)
        return None
    if data.get('t_age', checkpoint.t_age) != checkpoint.t_age:
        raise ValueError(f'Training age does not match the filename: {path}')

    generated = data['trajectories'][steps.index(GENERATION_STEP)].T
    real_subset = real_images[:checkpoint.data_size]
    if len(real_subset) != checkpoint.data_size or generated.shape != real_subset.shape:
        raise ValueError(f'Expected {checkpoint.data_size} matching images in {path}; got {generated.shape}.')
    gen_tensor = torch.as_tensor(generated, dtype=torch.float32, device=real_images.device)
    return checkpoint, compute_AAI_full(real_subset, gen_tensor)


def make_evaluation_worker(device, images):
    return partial(evaluate_trajectory, real_images=normalize_images(images, device))


def choose_training_ages(results):
    grouped = defaultdict(lambda: defaultdict(list))
    for result in results:
        if result is not None:
            checkpoint, metrics = result
            grouped[checkpoint.data_size][checkpoint.t_age].append((checkpoint.run_idx, metrics))

    selected = {}
    for data_size, ages in sorted(grouped.items()):
        summaries = {}
        for t_age, runs in sorted(ages.items()):
            values = np.array([metrics for _, metrics in sorted(runs)])
            summaries[t_age] = (values.mean(axis=0), values.std(axis=0), len(values))

        best_age = min(summaries, key=lambda age: (summaries[age][0][0], age))
        for t_age, (means, stds, run_count) in summaries.items():
            label = ' (selected)' if t_age == best_age else ''
            print(
                f'Size {data_size} | t_age {t_age} | runs {run_count} | '
                f'AAI {means[0]:.8f} +/- {stds[0]:.8f}{label}',
                flush=True,
            )
        means, stds, _ = summaries[best_age]
        selected[data_size] = (best_age, means, stds)
    return selected


def plot_metrics(selected):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    data_sizes = sorted(selected)
    mean_aais, mean_acc_S, mean_acc_T = np.array([selected[size][1] for size in data_sizes]).T
    std_aais, std_acc_S, std_acc_T = np.array([selected[size][2] for size in data_sizes]).T

    # Figure 1: AAI vs. dataset size.
    plt.figure(figsize=(12, 8))
    plt.plot(data_sizes, mean_aais, '-o', linewidth=5, markersize=10, color='purple')
    plt.fill_between(data_sizes, mean_aais - std_aais, mean_aais + std_aais, color='purple', alpha=0.2)
    if len(data_sizes) > 7:
        plt.axvline(x=data_sizes[7], color='black', linestyle='--', linewidth=5)

    plt.xscale('log')
    plt.xlabel(r'$N_{data}$', fontsize=39)
    plt.ylabel(r'${\cal E}^{{\rm{AAI}}}$', fontsize=39)
    plt.xticks(fontsize=31)
    plt.yticks(fontsize=31)
    plt.grid(True, which='both', linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig('aai_vs_datasize.pdf', dpi=300)
    plt.close()

    # Figure 2: Both class accuracies vs. dataset size.
    plt.figure(figsize=(12, 8))
    plt.plot(data_sizes, mean_acc_S, 'r--s', linewidth=5, markersize=9, label='$Acc_S$ ')
    plt.fill_between(data_sizes, mean_acc_S - std_acc_S, mean_acc_S + std_acc_S, color='red', alpha=0.2)
    plt.plot(data_sizes, mean_acc_T, 'b--^', linewidth=5, markersize=9, label='$Acc_T$ ')
    plt.fill_between(data_sizes, mean_acc_T - std_acc_T, mean_acc_T + std_acc_T, color='blue', alpha=0.2)
    plt.axhline(y=0.5, color='gray', linestyle=':', linewidth=8, alpha=0.8, label='Random Chance (0.5)')
    if len(data_sizes) > 7:
        plt.axvline(x=data_sizes[7], color='black', linestyle='--', linewidth=5)

    plt.xscale('log')
    plt.xlabel(r'$N_{data}$', fontsize=39)
    plt.ylabel('Probability', fontsize=39)
    plt.xticks(fontsize=31)
    plt.yticks(fontsize=31)
    plt.grid(True, which='both', linestyle='--', alpha=0.6)
    plt.legend(loc='best', fontsize=31)
    plt.tight_layout()
    plt.savefig('accuracy_vs_datasize.pdf', dpi=300)
    plt.close()

    # Figure 3: Selected training age vs. dataset size.
    best_ages = [selected[size][0] for size in data_sizes]
    plt.figure(figsize=(12, 8))
    plt.plot(data_sizes, best_ages, '-o', linewidth=5, markersize=10, color='teal')
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel(r'$N_{data}$', fontsize=39)
    plt.ylabel(r'$t_{\mathrm{age}}$', fontsize=39)
    plt.xticks(fontsize=31)
    plt.yticks(fontsize=31)
    plt.grid(True, which='both', linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig('optimal_tage_vs_datasize.pdf', dpi=300)
    plt.close()


def main():
    paths = find_run_files(TRAJECTORY_DIR, 'traj', 'npy')
    if not paths:
        raise SystemExit(f'No trajectories found in {TRAJECTORY_DIR}.')
    jobs = sorted(paths.items(), key=lambda job: (-job[0].data_size, job[0].run_idx, job[0].t_age))
    print(f'Evaluating {len(jobs)} trajectories at step {GENERATION_STEP}.', flush=True)
    images = load_mnist_images()
    results = run_jobs(jobs, make_evaluation_worker, images, description='Evaluating AAI')
    selected = choose_training_ages(results)
    if not selected:
        raise SystemExit(f'No trajectories contained a snapshot at step {GENERATION_STEP}.')
    plot_metrics(selected)


if __name__ == '__main__':
    main()

from functools import partial

import numpy as np
import torch

from config import N
from experiment_utils import (
    CHECKPOINT_DIR,
    GENERATION_STEP,
    TRAJECTORY_DIR,
    find_run_files,
    langevin_noise_scale,
    langevin_step,
    model_seed,
    run_jobs,
    save_numpy,
)


generation_seed = 29


def bias_path_for(j_path):
    return j_path.with_name(f'B_{j_path.name[2:]}')


def find_checkpoints():
    paths = find_run_files(CHECKPOINT_DIR, 'checkpoint', 'npz')
    for checkpoint, j_path in find_run_files(CHECKPOINT_DIR, 'J', 'npy').items():
        if checkpoint in paths:
            continue
        bias_path = bias_path_for(j_path)
        if not bias_path.is_file():
            print(f'Skipping {j_path} because {bias_path} is missing.', flush=True)
            continue
        paths[checkpoint] = j_path
    return sorted(paths.items(), key=lambda job: (-job[0].data_size, job[0].run_idx, job[0].t_age))


def load_weights(path, device):
    if path.suffix == '.npz':
        with np.load(path) as checkpoint:
            J, bias = checkpoint['J'], checkpoint['B']
    else:
        J, bias = np.load(path), np.load(bias_path_for(path))
    J_tensor = torch.as_tensor(J, dtype=torch.float32, device=device)
    bias_tensor = torch.as_tensor(bias, dtype=torch.float32, device=device)
    return J_tensor, bias_tensor


@torch.inference_mode()
def generate_trajectory(job, noise_scale, device):
    checkpoint, path = job
    print(f'Generating {checkpoint.name} on {device}', flush=True)
    J, bias = load_weights(path, device)
    bias_column = bias.unsqueeze(1)

    # Use the same initial state and noise stream for a run at each training age.
    seed = model_seed(generation_seed, checkpoint.data_size, checkpoint.run_idx)
    generator = torch.Generator(device=device).manual_seed(seed)
    state = torch.randn((N, checkpoint.data_size), device=device, generator=generator)
    for _ in range(GENERATION_STEP):
        state = langevin_step(state, J, bias_column, noise_scale, generator)

    payload = {
        'steps': [GENERATION_STEP],
        'data_size': checkpoint.data_size,
        'run_idx': checkpoint.run_idx,
        't_age': checkpoint.t_age,
        'generated_count': checkpoint.data_size,
        'trajectories': state.tanh().unsqueeze(0).cpu().numpy(),
    }
    save_numpy(TRAJECTORY_DIR / f'traj_{checkpoint.name}.npy', np.save, payload)


def make_generation_worker(device):
    return partial(generate_trajectory, noise_scale=langevin_noise_scale(device), device=device)


def main():
    jobs = find_checkpoints()
    if not jobs:
        raise SystemExit(f'No complete checkpoints found in {CHECKPOINT_DIR}.')
    TRAJECTORY_DIR.mkdir(parents=True, exist_ok=True)
    print(f'Generating each of {len(jobs)} checkpoints for {GENERATION_STEP} steps.', flush=True)
    run_jobs(jobs, make_generation_worker, description='Generating trajectories')
    print('All trajectories saved successfully.', flush=True)


if __name__ == '__main__':
    main()

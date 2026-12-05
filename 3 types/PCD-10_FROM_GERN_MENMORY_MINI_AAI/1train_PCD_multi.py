from functools import partial
import math

import numpy as np
import torch

from config import N, T, g, eta, k, b_size, lambda1, N_model
from experiment_utils import (
    CHECKPOINT_DIR,
    Checkpoint,
    langevin_noise_scale,
    langevin_step,
    load_mnist_images,
    model_seed,
    normalize_images,
    run_jobs,
    save_numpy,
)


num_runs = 5
target_steps = 117107
target_save_steps = [round(201 * (1.7 ** i)) for i in range(3, 13)]
training_seed = 29


@torch.no_grad()
def train_model(job, matrix, initial_weights, noise_scale, device):
    data_size, run_idx = job
    print(f'Training size {data_size}, run {run_idx} on {device}', flush=True)
    generator = torch.Generator(device=device).manual_seed(model_seed(training_seed, data_size, run_idx))
    J = torch.nn.Parameter(initial_weights[run_idx].clone())
    B_bias = torch.nn.Parameter(torch.zeros(N, device=device))
    bias_column = B_bias.unsqueeze(1)
    optimizer = torch.optim.Adam([
        {'params': [J], 'weight_decay': lambda1},
        {'params': [B_bias], 'weight_decay': 0.0},
    ], lr=eta)

    state = torch.randn((N, N_model), device=device, generator=generator)
    batch_size = min(data_size, b_size)
    save_steps = set(target_save_steps)
    global_step = 0

    while global_step < target_steps:
        shuffled = torch.randperm(data_size, device=device, generator=generator)
        for indices in shuffled.split(batch_size):
            batch = matrix.index_select(1, indices)
            phi_data = batch.tanh()
            x_h_data = batch - J @ phi_data - bias_column
            data_grad_J = (1 / (T * batch.shape[1])) * x_h_data @ phi_data.T

            for _ in range(k):
                state = langevin_step(state, J, bias_column, noise_scale, generator)

            phi_model = state.tanh()
            x_h_model = state - J @ phi_model - bias_column
            model_grad_J = (1 / (T * state.shape[1])) * x_h_model @ phi_model.T

            optimizer.zero_grad()
            J.grad = model_grad_J - data_grad_J
            J.grad.fill_diagonal_(0)
            B_bias.grad = (1 / T) * (x_h_model.mean(dim=1) - x_h_data.mean(dim=1))
            optimizer.step()

            global_step += 1
            if global_step in save_steps:
                checkpoint = Checkpoint(data_size, run_idx, global_step)
                path = CHECKPOINT_DIR / f'checkpoint_{checkpoint.name}.npz'
                save_numpy(path, np.savez, J=J.detach().cpu().numpy(), B=B_bias.detach().cpu().numpy())
                print(f'Saved {path}', flush=True)
            if global_step == target_steps:
                break


def make_training_worker(device, images):
    matrix = normalize_images(images, device).clamp_(-0.97, 0.97).atanh_().T

    # Initialize on CPU so each run starts from the same J across sizes and GPUs.
    generator = torch.Generator().manual_seed(training_seed)
    initial_weights = []
    for _ in range(num_runs):
        J = torch.randn(N, N, generator=generator) * math.sqrt((g ** 2) / N)
        J.fill_diagonal_(0)
        initial_weights.append(J.to(device))

    return partial(
        train_model, matrix=matrix, initial_weights=initial_weights,
        noise_scale=langevin_noise_scale(device), device=device,
    )


def main():
    images = load_mnist_images()
    data_sizes = sorted({min(int(5 * 1.5 ** i), len(images)) for i in range(20)})
    print(f'Scheduled dataset sizes: {data_sizes}', flush=True)
    print(f'Checkpoint t_ages: {target_save_steps}', flush=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    jobs = [(size, run_idx) for size in reversed(data_sizes) for run_idx in range(num_runs)]
    run_jobs(jobs, make_training_worker, images, description='Training models')
    print('All models trained and saved successfully.', flush=True)


if __name__ == '__main__':
    main()

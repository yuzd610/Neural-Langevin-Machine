from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import multiprocessing
from tqdm import tqdm

from config import delta_t, T


CHECKPOINT_DIR = Path('checkpoints_by_size')
TRAJECTORY_DIR = Path('generated_trajectories')
GENERATION_STEP = 50000
# Untagged files came from the previous 20,000-update training script.
LEGACY_TRAINING_AGE = 20000


@dataclass(frozen=True)
class Checkpoint:
    data_size: int
    run_idx: int
    t_age: int

    @property
    def name(self):
        return f'size_{self.data_size}_run_{self.run_idx}_t_age_{self.t_age}'


def find_run_files(directory, prefix, extension):
    pattern = re.compile(rf'{prefix}_size_(\d+)_run_(\d+)(?:_t_age_(\d+))?\.{extension}')
    files = {}
    for path in sorted(directory.glob(f'{prefix}_size_*.{extension}')):
        match = pattern.fullmatch(path.name)
        if match is None:
            continue
        size, run_idx, age = match.groups()
        checkpoint = Checkpoint(int(size), int(run_idx), int(age) if age else LEGACY_TRAINING_AGE)
        if age is not None or checkpoint not in files:
            files[checkpoint] = path
    return files


def save_numpy(path, writer, *args, **kwargs):
    output = NamedTemporaryFile(mode='wb', dir=path.parent, suffix='.tmp', delete=False)
    temporary_path = Path(output.name)
    try:
        with output:
            writer(output, *args, **kwargs)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_mnist_images():
    from torchvision.datasets import MNIST

    digits = torch.tensor([1, 3, 6])
    selected = []
    for train in (True, False):
        dataset = MNIST(root='./data', train=train, download=True)
        selected.append(dataset.data[torch.isin(dataset.targets, digits)])
    return torch.cat(selected).flatten(start_dim=1)


def normalize_images(images, device):
    return images.to(device, dtype=torch.float32).div_(255).mul_(2).sub_(1)


def model_seed(seed, data_size, run_idx):
    sequence = np.random.SeedSequence([seed, data_size, run_idx])
    return sequence.generate_state(1, dtype=np.uint64).item()


def langevin_noise_scale(device):
    return torch.sqrt(torch.tensor(2 * T * delta_t, device=device))


def langevin_step(state, J, bias_column, noise_scale, generator):
    phi = state.tanh()
    h = J @ phi
    delta_J = J.T @ (h - state + bias_column)
    noise = torch.randn(state.shape, device=state.device, generator=generator)
    return (
        (1 - delta_t) * state
        + delta_t * (h + bias_column)
        - delta_t * (1.0 - phi.square()) * delta_J
        + noise_scale * noise
    )


_worker = None


def _setup_worker(device, make_worker, worker_args):
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        torch.set_num_threads(1)
        print(f'Using {device}: {torch.cuda.get_device_name(device)}', flush=True)
    else:
        print('Using CPU', flush=True)
    return make_worker(device, *worker_args)


def _init_gpu_worker(next_device, make_worker, worker_args):
    global _worker
    with next_device.get_lock():
        device_index = next_device.value
        next_device.value += 1
    _worker = _setup_worker(torch.device('cuda', device_index), make_worker, worker_args)


def _run_job(job):
    return _worker(job)


def run_jobs(jobs, make_worker, *worker_args, description):
    num_gpus = min(torch.cuda.device_count(), len(jobs))
    if num_gpus <= 1:
        device = torch.device('cuda:0' if num_gpus else 'cpu')
        worker = _setup_worker(device, make_worker, worker_args)
        return [worker(job) for job in tqdm(jobs, desc=description, mininterval=10)]

    context = multiprocessing.get_context('spawn')
    next_device = context.Value('i', 0)
    with ProcessPoolExecutor(
        max_workers=num_gpus,
        mp_context=context,
        initializer=_init_gpu_worker,
        initargs=(next_device, make_worker, worker_args),
    ) as pool:
        futures = [pool.submit(_run_job, job) for job in jobs]
        try:
            completed = tqdm(as_completed(futures), total=len(futures), desc=description, mininterval=10)
            return [future.result() for future in completed]
        finally:
            for future in futures:
                future.cancel()

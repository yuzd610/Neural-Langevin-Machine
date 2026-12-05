import os
import glob
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
import re  # Use regular expressions for accurate filename parsing and sorting

from config import delta_t, N, T,  N_gen

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(29)


def phi_prime(x):
    return 1.0 - torch.tanh(x) ** 2


# ==========================================
# 1. Core Parameters and Timestep Setup
# ==========================================
batch_size = N_gen
noise_size = torch.sqrt(torch.tensor(2 * T * delta_t, device=device))

# Generate logarithmic timesteps: 5 * 1.5^i
num_log_steps = 25
log_steps = [int(round(5 * (1.5 ** i))) for i in range(num_log_steps)]
max_step = max(log_steps)

print(f"Total logarithmic timesteps to sample: {len(log_steps)}\n{log_steps}")
print(f"Maximum iteration steps per model: {max_step}")

# ==========================================
# 2. Batch Loading Models and Generating Trajectories
# ==========================================
checkpoint_dir = 'checkpoints'  # Path where your models are stored
output_dir = 'generated_trajectories'
os.makedirs(output_dir, exist_ok=True)

# Define a sorting key function to ensure files are sorted by run number, 
# and then by step number within each run.
def sort_key(filepath):
    filename = os.path.basename(filepath)
    # Matches format like: J_run_1_idx_0_step_201.npy
    match = re.search(r'run_(\d+)_idx_\d+_step_(\d+)', filename)
    if match:
        run_num = int(match.group(1))
        step_num = int(match.group(2))
        return (run_num, step_num)
    return (0, 0)

# Get all J matrix files and apply the custom sort
raw_j_files = glob.glob(os.path.join(checkpoint_dir, 'J_run_*_step_*.npy'))
j_files = sorted(raw_j_files, key=sort_key)

if not j_files:
    print(f"No model files found in {checkpoint_dir}!")

for j_path in j_files:
    # Replace only the prefix of the filename to avoid errors 
    # if the parent folder name contains 'J_'
    filename_j = os.path.basename(j_path)
    filename_b = filename_j.replace('J_', 'B_', 1) 
    b_path = os.path.join(checkpoint_dir, filename_b)

    if not os.path.exists(b_path):
        print(f"Warning: Corresponding bias file {b_path} not found. Skipping this model.")
        continue

    # Extract model identifier (e.g., run_1_idx_0_step_201)
    model_name = filename_j.replace('J_', '', 1).replace('.npy', '')
    print(f"\n---> Evaluating model: {model_name}")

    # Load parameters for the current model
    J = torch.from_numpy(np.load(j_path)).float().to(device)
    B_bias = torch.from_numpy(np.load(b_path)).float().to(device)

    # Initialize the starting point for Langevin dynamics y_current (Shape: N, batch_size)
    # A new random starting point is initialized for every model (different runs and steps)
    y_current = torch.randn(size=(N, batch_size), device=device)

    # Tensor to store results at the critical timesteps (Shape: len(log_steps), N, batch_size)
    saved_trajectories = torch.zeros((len(log_steps), N, batch_size), device=device)

    # Dynamic iteration process
    for step in tqdm(range(max_step + 1), desc=f"Simulating {model_name}"):

        # If current step is in the predefined log timesteps, record state
        # (Store the tanh-activated state directly)
        if step in log_steps:
            idx = log_steps.index(step)
            saved_trajectories[idx] = torch.tanh(y_current)

        # Langevin dynamics physical update
        tanh_Y = torch.tanh(y_current)
        h = J @ tanh_Y
        delta_h = h - y_current + B_bias.unsqueeze(1)
        delta_J = J.T @ delta_h

        # Calculate next state of y_current
        y_current = (
                (1 - delta_t) * y_current +
                delta_t * (h + B_bias.unsqueeze(1)) -
                delta_t * phi_prime(y_current) * delta_J +
                noise_size * torch.randn(N, batch_size, device=device)
        )

    # 3. Save generated multi-step trajectories to local disk
    save_data = {
        'steps': log_steps,
        'trajectories': saved_trajectories.cpu().numpy()  # Convert back to numpy for storage
    }

    # Output filename includes the run_x identifier, e.g., traj_run_1_idx_0_step_201.npy
    out_path = os.path.join(output_dir, f'traj_{model_name}.npy')
    np.save(out_path, save_data)

print("\nAll model trajectories generated successfully!")
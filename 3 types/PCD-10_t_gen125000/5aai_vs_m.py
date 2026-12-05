import os
import glob
import re
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

# ==========================================
# 0. Configuration and Device
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

MAX_SAMPLES = 10000

# ==========================================
# 1. Core AAI Calculation Function
# ==========================================
def compute_AAI_full(real_data, gen_data):
    """
    Calculate Adversarial Accuracy Improvement (AAI) error.
    The shapes of real_data and gen_data must be identical, i.e., (N_samples, 784).
    """
    N_s = real_data.shape[0]
    combined = torch.cat((real_data, gen_data), dim=0)
    labels = torch.cat((torch.zeros(N_s, device=device), torch.ones(N_s, device=device)))

    dist_matrix = torch.cdist(combined, combined, p=2)
    dist_matrix.fill_diagonal_(1e9)

    nn_indices = torch.argmin(dist_matrix, dim=1)
    nn_labels = labels[nn_indices]

    matches = (nn_labels == labels).float()
    acc_S = matches[:N_s].mean().item()
    acc_T = matches[N_s:].mean().item()

    aai_error = 0.5 * ((acc_S - 0.5) ** 2 + (acc_T - 0.5) ** 2)
    return aai_error

# ==========================================
# 2. Prepare Real Dataset (Extract 10000 samples)
# ==========================================
print("Loading MNIST dataset...")
transform = transforms.ToTensor()
mnist_train_full = datasets.MNIST(root='./data', train=True, download=True, transform=transform)

desired_nums = [1, 3, 6]
mask = torch.isin(mnist_train_full.targets, torch.tensor(desired_nums))
selected_indices = mask.nonzero().squeeze()
mnist_train_selected = Subset(mnist_train_full, selected_indices)

real_data_loader = DataLoader(mnist_train_selected, batch_size=MAX_SAMPLES, shuffle=False)
images_real, _ = next(iter(real_data_loader))

# Map to [-1, 1] and flatten, shape becomes (10000, 784)
S_tensor = (images_real.view(-1, 784) * 2 - 1).to(device)

# ==========================================
# 3. Find the generated trajectory file corresponding to the maximum t_age
# ==========================================
traj_dir = 'generated_trajectories'
traj_files = glob.glob(os.path.join(traj_dir, 'traj_*.npy'))

if not traj_files:
    raise FileNotFoundError(f"No trajectory files found in {traj_dir}")

parsed_files = []
for f in traj_files:
    match = re.search(r'step_(\d+)', os.path.basename(f))
    if match:
        parsed_files.append((int(match.group(1)), f))

# Sort by step and pick the last one (i.e., max t_age)
parsed_files.sort(key=lambda x: x[0])
max_step_val, target_file = parsed_files[-1]

print(f"Selected model with max t_age (step {max_step_val}): {os.path.basename(target_file)}")

# Load trajectory data
data = np.load(target_file, allow_pickle=True).item()
trajectories = data['trajectories']  # Shape: (num_steps, 784, 10000)

# Extract the end of the trajectory (last time step) and transpose to ensure shape (10000, 784)
raw_T = torch.from_numpy(trajectories[-1]).float().to(device)
if raw_T.shape[0] == 784:
    T_tensor = raw_T.T
else:
    T_tensor = raw_T

print(f"Real data shape: {S_tensor.shape}, Generated data shape: {T_tensor.shape}")

# ==========================================
# 4. Generate logarithmically distributed m values and compute AAI
# ==========================================
# Take about 15 points between 100 and 10000 (logarithmic scale)
num_points = 15
m_values = np.logspace(np.log10(100), np.log10(MAX_SAMPLES), num=num_points, dtype=int)
m_values = sorted(list(set(m_values))) # Remove duplicates and sort to prevent duplicate m values caused by rounding

aai_results = []

print("\nCalculating AAI vs m...")
for m in tqdm(m_values, desc="Computing AAI"):
    # Slice the first m images
    S_subset = S_tensor[:m]
    T_subset = T_tensor[:m]
    
    # Calculate current AAI
    aai = compute_AAI_full(S_subset, T_subset)
    aai_results.append(aai)

# ==========================================
# 5. Plot Results
# ==========================================
plt.figure(figsize=(10, 6))
plt.plot(m_values, aai_results, marker='o', linewidth=2.5, color='b', markersize=8)

plt.xscale('log')

# Increase font size by 1.5x (16 -> 24)
plt.xlabel('Number of Samples ', fontsize=24)
plt.ylabel(r'${\cal E}^{{\rm{AAI}}}$', fontsize=24)

# Increase title font size by 1.5x (14 -> 21) and modify to t_age format
# Note: use rf-string to support LaTeX format and Python variable insertion
plt.title(rf'AAI Error vs Number of Samples' + '\n' + rf'($t_{{age}} = {max_step_val}$, End of Trajectory)', fontsize=21)

# Increase tick numbers font size by 1.5x (12 -> 18)
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)

plt.grid(True, which="both", linestyle="--", alpha=0.6)

plt.tight_layout()
plt.savefig('aai_vs_m.pdf', dpi=300)
plt.show()

print("\nProcess completed successfully! Figure saved as 'aai_vs_m.pdf'.")
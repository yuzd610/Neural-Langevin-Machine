import os
import glob
import re
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from collections import defaultdict
from config import  N_gen
# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ==========================================
# 1. Data Preparation
# ==========================================
transform = transforms.ToTensor()
mnist_train_full = datasets.MNIST(root='./data', train=True, download=True, transform=transform)

# Digit filtering logic
desired_nums = [1, 3, 6]
mask = torch.isin(mnist_train_full.targets, torch.tensor(desired_nums))
selected_indices = mask.nonzero().squeeze()

mnist_train_selected = Subset(mnist_train_full, selected_indices)
print(f"Filtered dataset size: {len(mnist_train_selected)}")

SAMPLE_SIZE = N_gen
real_data_loader = DataLoader(mnist_train_selected, batch_size=SAMPLE_SIZE, shuffle=False)
images_real, _ = next(iter(real_data_loader))

# Map to [-1, 1] and flatten
S_tensor = (images_real.view(-1, 784) * 2 - 1).to(device)


# ==========================================
# 2. Core Metrics (AAI Metric)
# ==========================================
def compute_AAI_full(real_data, gen_data):
    """
    Computes Adversarial Accuracy Improvement (AAI) error based on
    nearest neighbor classification between real and generated samples.
    """
    N_s = real_data.shape[0]
    combined = torch.cat((real_data, gen_data), dim=0)
    labels = torch.cat((torch.zeros(N_s, device=device), torch.ones(N_s, device=device)))

    # Compute distance matrix (Consumes VRAM; approx 1.6GB for 10,000 samples)
    dist_matrix = torch.cdist(combined, combined, p=2)
    dist_matrix.fill_diagonal_(1e9)

    nn_indices = torch.argmin(dist_matrix, dim=1)
    nn_labels = labels[nn_indices]

    matches = (nn_labels == labels).float()
    acc_S = matches[:N_s].mean().item()
    acc_T = matches[N_s:].mean().item()

    aai_error = 0.5 * ((acc_S - 0.5) ** 2 + (acc_T - 0.5) ** 2)
    return aai_error, acc_S, acc_T


# ==========================================
# 3. Parsing and Batch Calculation (Multiple Runs)
# ==========================================
traj_dir = 'generated_trajectories'
traj_files = glob.glob(os.path.join(traj_dir, 'traj_run_*_step_*.npy'))

# Use a dictionary to collect metric data for each run at every step
# Structure: {step: {'aai': [], 'acc_S': [], 'acc_T': []}}
step_metrics = defaultdict(lambda: {'aai': [], 'acc_S': [], 'acc_T': []})

print(f"\nFound {len(traj_files)} trajectory files. Starting AAI calculation...")

for f_path in tqdm(traj_files, desc="Processing Models"):
    # Parse run and step values from filename
    match = re.search(r'run_(\d+)_idx_\d+_step_(\d+)', os.path.basename(f_path))
    if not match:
        continue
    
    run_val = int(match.group(1))
    step_val = int(match.group(2))

    data = np.load(f_path, allow_pickle=True).item()
    trajectories = data['trajectories']

    # Extract trajectory data from the last generation timestep
    raw_T = torch.from_numpy(trajectories[-1]).float().to(device)
    
    # Ensure dimensions match (N_samples, 784)
    T_tensor = raw_T.T[:SAMPLE_SIZE] if raw_T.shape[0] == 784 else raw_T[:SAMPLE_SIZE]

    err, as_val, at_val = compute_AAI_full(S_tensor, T_tensor)

    # Record evaluation results for the current run at this step
    step_metrics[step_val]['aai'].append(err)
    step_metrics[step_val]['acc_S'].append(as_val)
    step_metrics[step_val]['acc_T'].append(at_val)

# === Aggregate Statistical Results (Mean & Std) ===
sorted_steps = sorted(step_metrics.keys())

mean_aai, std_aai = [], []
mean_acc_S, std_acc_S = [], []
mean_acc_T, std_acc_T = [], []

for step in sorted_steps:
    metrics = step_metrics[step]
    
    mean_aai.append(np.mean(metrics['aai']))
    std_aai.append(np.std(metrics['aai']))
    
    mean_acc_S.append(np.mean(metrics['acc_S']))
    std_acc_S.append(np.std(metrics['acc_S']))
    
    mean_acc_T.append(np.mean(metrics['acc_T']))
    std_acc_T.append(np.std(metrics['acc_T']))

# Convert to numpy arrays for easier vector operations
mean_aai, std_aai = np.array(mean_aai), np.array(std_aai)
mean_acc_S, std_acc_S = np.array(mean_acc_S), np.array(std_acc_S)
mean_acc_T, std_acc_T = np.array(mean_acc_T), np.array(std_acc_T)


# ==========================================
# 4. Figure 1: AAI Evolution over t_age (With Error Bars)
# ==========================================
plt.figure(figsize=(10, 8))

# Plot AAI curve with error bars/shadowed error bands
plt.plot(sorted_steps, mean_aai, 'k-o', linewidth=3, markersize=8, label=r'${\cal E}^{{\rm{AAI}}}$ (Mean)')
plt.fill_between(sorted_steps, mean_aai - std_aai, mean_aai + std_aai, color='k', alpha=0.2, label='±1 Std Dev')

plt.xscale('log')
plt.xlabel(r'$t_{age} \, [\mathrm{parameter \ updates}]$', fontsize=30)
plt.ylabel(r'${\cal E}^{{\rm{AAI}}}$', fontsize=30)
plt.xticks(fontsize=26)
plt.yticks(fontsize=26)
plt.grid(True, which="both", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig('aai_vs_tage_with_error.pdf', dpi=300)

# ==========================================
# 5. Figure 2: Acc_S and Acc_T Evolution over t_age (With Error Bars)
# ==========================================
plt.figure(figsize=(10, 8))

# Acc_S: Red line + shadow
plt.plot(sorted_steps, mean_acc_S, 'r-s', linewidth=2.5, markersize=8, label='$Acc_S$ (Real Data)')
plt.fill_between(sorted_steps, mean_acc_S - std_acc_S, mean_acc_S + std_acc_S, color='red', alpha=0.2)

# Acc_T: Blue line + shadow
plt.plot(sorted_steps, mean_acc_T, 'b-^', linewidth=2.5, markersize=8, label='$Acc_T$ (Generated Data)')
plt.fill_between(sorted_steps, mean_acc_T - std_acc_T, mean_acc_T + std_acc_T, color='blue', alpha=0.2)

# Random chance baseline
plt.axhline(y=0.5, color='gray', linestyle=':', linewidth=2.5, alpha=0.8, label='Random Chance (0.5)')

plt.xscale('log')
plt.xlabel(r'$t_{age} \, [\mathrm{parameter \ updates}]$', fontsize=30)
plt.ylabel('Accuracy', fontsize=30)
plt.xticks(fontsize=26)
plt.yticks(fontsize=26)
plt.grid(True, which="both", linestyle="--", alpha=0.4)
plt.legend(loc='best', fontsize=23, frameon=True)
plt.tight_layout()
plt.savefig('acc_vs_tage_with_error.pdf', dpi=300)

# Display all plots
plt.show()
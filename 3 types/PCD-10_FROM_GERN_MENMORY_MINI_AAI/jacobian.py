import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset, ConcatDataset
import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
# 1. Device and Path Setup
# ==============================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else '.'
CHECKPOINT_DIR = os.path.join(BASE_DIR, 'checkpoints_by_size')
OUTPUT_DIR = os.path.join(BASE_DIR, 'jacobian_spectra_and_images')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------------------------
# Configuration Interface: Target digits, dataset sizes, and run index
# ------------------------------------------------------------------------------
TARGET_DIGITS = [1, 3, 6]       # Target digit classes to analyze
COMPARE_SIZES = [16, 192]       # Dataset sizes to compare (memorization vs generalization)
RUN_IDX = 0                     # Model checkpoint run index (0 to 4)


# ==============================================================================
# 2. Load MNIST Training Data (Consistent with 1train_PCD_multi.py)
# ==============================================================================
print("\n" + "=" * 60)
print("Loading and preparing MNIST dataset...")
print("=" * 60)

transform = transforms.ToTensor()
mnist_train_full = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
mnist_test_full = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_mask = torch.isin(mnist_train_full.targets, torch.tensor([1, 3, 6]))
mnist_train_selected = Subset(mnist_train_full, train_mask.nonzero().squeeze())

test_mask = torch.isin(mnist_test_full.targets, torch.tensor([1, 3, 6]))
mnist_test_selected = Subset(mnist_test_full, test_mask.nonzero().squeeze())

# Concatenate datasets
all_data = ConcatDataset([mnist_train_selected, mnist_test_selected])
data_loader_full = DataLoader(all_data, batch_size=len(all_data), shuffle=False)

images, labels = next(iter(data_loader_full))
images = images.to(device)

# Preprocessing pipeline: scale to [-1, 1], clip, and map via atanh
scaled_matrix = images.squeeze(1) * 2 - 1
epsilon = 0.03
clipped_matrix = torch.clamp(scaled_matrix, min=-1.0 + epsilon, max=1.0 - epsilon)
transformed_matrix = torch.atanh(clipped_matrix)

# State matrix shape: (784, Total_Images)
matrix = transformed_matrix.reshape(transformed_matrix.shape[0], -1).T

# ------------------------------------------------------------------------------
# Select representative samples for digits 1, 3, and 6
# (Prioritize the first 16 samples so that both size=16 and size=192 saw them during training)
# ------------------------------------------------------------------------------
selected_images_info = {}
min_size = min(COMPARE_SIZES)

for target in TARGET_DIGITS:
    found = False
    for idx in range(min_size):
        if labels[idx].item() == target:
            selected_images_info[target] = {
                'data_idx': idx,
                'x_star': matrix[:, idx].clone(),
                'img_2d': images[idx].squeeze().cpu().numpy()
            }
            found = True
            print(f"  -> Target Digit {target} selected from Training Data Index: {idx}")
            break
            
    if not found:
        for idx in range(len(labels)):
            if labels[idx].item() == target:
                selected_images_info[target] = {
                    'data_idx': idx,
                    'x_star': matrix[:, idx].clone(),
                    'img_2d': images[idx].squeeze().cpu().numpy()
                }
                print(f"  -> [Notice] Digit {target} selected from Index: {idx}")
                break


# ==============================================================================
# 3. Dynamic Jacobian Matrix Computation (Real Symmetric Matrix)
# ==============================================================================
def compute_jacobian(x, J, B):
    """
    Computes the Jacobian matrix D = dF/dx of the deterministic gradient force (Eq. 3 in paper).
    Parameters:
        x: (N,) Synaptic current vector
        J: (N, N) Weight matrix (zero diagonal)
        B: (N,) Bias vector
    Returns:
        D: (N, N) Real symmetric Jacobian matrix
    """
    N = x.shape[0]
    phi = torch.tanh(x)
    phi_p = 1.0 - phi ** 2               # \phi'(x)
    phi_pp = -2.0 * phi * phi_p          # \phi''(x)

    h = J @ phi + B                      # h_i = sum_j J_ij phi(x_j) + b_i
    residual = h - x                     # (h - x)
    feedback = J.T @ residual            # sum_k J_ki (h_k - x_k)

    Phi_p_mat = torch.diag(phi_p)
    diag_feedback = torch.diag(phi_pp * feedback)
    diag_I = torch.eye(N, device=x.device)

    JT_J = J.T @ J
    bilinear_term = Phi_p_mat @ JT_J @ Phi_p_mat
    linear_terms = J @ Phi_p_mat + Phi_p_mat @ J.T

    # Assemble Jacobian: D = -I + J Phi' + Phi' J^T - Phi' (J^T J) Phi' - diag(phi'' * feedback)
    D = -diag_I + linear_terms - bilinear_term - diag_feedback

    # Enforce exact numerical symmetry
    D = 0.5 * (D + D.T)
    return D


# ==============================================================================
# 4. Compute Jacobian Spectra and Plot
# ==============================================================================
print("\n" + "=" * 60)
print("Computing spectra and saving figures...")
print("=" * 60)

# 1. Save standard MNIST input images as PDF
for digit in TARGET_DIGITS:
    img_save_path = os.path.join(OUTPUT_DIR, f'figure_mnist_digit_{digit}.pdf')
    plt.figure(figsize=(4, 4))
    plt.imshow(selected_images_info[digit]['img_2d'], cmap='gray')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(img_save_path, format='pdf', bbox_inches='tight', pad_inches=0, dpi=300)
    plt.close()
    print(f"  -> Saved training image to: {img_save_path}")

# 2. Iterate through configurations and plot individual density histograms
column_colors = plt.get_cmap('tab10').colors
row_opacities = np.linspace(0.9, 0.45, len(COMPARE_SIZES))
for size, opacity in zip(COMPARE_SIZES, row_opacities):
    j_path = os.path.join(CHECKPOINT_DIR, f'J_size_{size}_run_{RUN_IDX}.npy')
    b_path = os.path.join(CHECKPOINT_DIR, f'B_size_{size}_run_{RUN_IDX}.npy')

    if not (os.path.exists(j_path) and os.path.exists(b_path)):
        print(f"  [Warning] Missing checkpoint for Size={size}, Run={RUN_IDX}. Skipping.")
        continue

    J = torch.from_numpy(np.load(j_path)).float().to(device)
    B = torch.from_numpy(np.load(b_path)).float().to(device)

    for column, digit in enumerate(TARGET_DIGITS):
        info = selected_images_info[digit]
        x_star = info['x_star']

        with torch.no_grad():
            D = compute_jacobian(x_star, J, B)
            # Solve exact real eigenvalues for symmetric matrix
            eigenvalues = torch.linalg.eigvalsh(D).cpu().numpy()

        item_name = f"size_{size}_digit_{digit}_idx_{info['data_idx']}"

        # ----------------------------------------------------------------------
        # Plot Pure Normalized Probability Density Histogram (.pdf)
        # ----------------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(10, 8), dpi=300)

        ax.hist(
            eigenvalues,
            bins=50,
            density=True,
            log=True,
            color=column_colors[column % len(column_colors)],
            edgecolor='black',
            linewidth=0.6,
            alpha=opacity
        )

        # Typography styling (Ticks: 26, Labels: 32)
        ax.set_xlabel(r'Eigenvalue $\lambda$', fontsize=32)
        ax.set_ylabel(r'Probability Density $P(\lambda)$', fontsize=32)
        ax.tick_params(axis='both', which='major', labelsize=26)
        ax.grid(True, linestyle=':', alpha=0.6)

        fig.tight_layout()

        # Save spectrum as PDF
        pdf_save_path = os.path.join(OUTPUT_DIR, f'spectrum_{item_name}.pdf')
        plt.savefig(pdf_save_path, format='pdf', bbox_inches='tight')
        plt.close()
        
        # 计算特征值大于 0 的百分比及个数
        pos_ratio = np.mean(eigenvalues > 0) * 100
        pos_count = np.sum(eigenvalues > 0)
        total_count = len(eigenvalues)

        print(f"  -> Saved spectrum: {pdf_save_path} | Range: [{eigenvalues.min():.2f}, {eigenvalues.max():.2f}] | λ > 0: {pos_ratio:.2f}% ({pos_count}/{total_count})")

print("\n" + "=" * 60)
print(f"All outputs saved successfully to: {OUTPUT_DIR}")
print("=" * 60)

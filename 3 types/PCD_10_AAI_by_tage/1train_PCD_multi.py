import torch
from torchvision import datasets, transforms
from torch.utils.data import Dataset, DataLoader, Subset, ConcatDataset
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import os

# config is already defined; mapping local variables here
from config import delta_t, N, g, n, N_data, k, T, eta, b_size, lambda1, N_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


def square_mean_torch(tensor):
    return torch.sum(torch.square(tensor)) / tensor.numel()


# Derivative of the activation function
phi_prime = lambda x: 1.0 - torch.tanh(x) ** 2

# --- 1. Data Preparation (Executed only once) ---
print("Preparing data...")
transform = transforms.ToTensor()
desired_nums = [1, 3, 6]

mnist_train_full = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
mnist_test_full = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

# Filter dataset for specific digits
train_mask = torch.isin(mnist_train_full.targets, torch.tensor(desired_nums))
mnist_train_selected = Subset(mnist_train_full, train_mask.nonzero().squeeze())

test_mask = torch.isin(mnist_test_full.targets, torch.tensor(desired_nums))
mnist_test_selected = Subset(mnist_test_full, test_mask.nonzero().squeeze())

# Combine and load data
all_data = ConcatDataset([mnist_train_selected, mnist_test_selected])
data_loader = DataLoader(all_data, batch_size=N_data, shuffle=False)

images, _ = next(iter(data_loader))
images = images.to(device)

# Data Preprocessing
scaled_matrix = images.squeeze(1) * 2 - 1
epsilon = 0.03
clipped_matrix = torch.clamp(scaled_matrix, min=-1.0 + epsilon, max=1.0 - epsilon)
transformed_matrix = torch.atanh(clipped_matrix)

# Dynamically get image count to prevent mismatch between N_image and actual filtered count
matrix = transformed_matrix.reshape(transformed_matrix.shape[0], -1).T  # Shape: (N, Actual_N_image)

class ColumnDataset(Dataset):
    def __init__(self, X): self.X = X
    def __len__(self): return self.X.size(1)
    def __getitem__(self, idx): return self.X[:, idx]

dataset = ColumnDataset(matrix)
dataloader = DataLoader(dataset, batch_size=b_size, shuffle=True)

# --- Prepare Saving Strategy ---
os.makedirs('checkpoints', exist_ok=True)  # Directory for intermediate models
# Pre-calculate steps to save, using an exponential scale rounded to integers
target_save_steps = [round(201 * (1.7 ** i)) for i in range(11)]
print(f"Scheduled global steps for saving: {target_save_steps}")
# Convert to dictionary for easy tracking of indices
save_step_dict = {step: idx for idx, step in enumerate(target_save_steps)}

num_runs = 5
all_kl_norms = []  # Store KL norms for all runs for final visualization

# --- Independent Training of 5 Models ---
for run in range(1, num_runs + 1):
    print(f"\n{'='*20} Starting Run {run}/{num_runs} {'='*20}")
    
    # --- 2. Model Initialization (Re-initialize for each run) ---
    initial_J = torch.randn(N, N, device=device) * torch.sqrt(torch.tensor((g ** 2) / N, device=device))
    # Crucial: Zero out the diagonal at initialization
    initial_J.fill_diagonal_(0)
    J = torch.nn.Parameter(initial_J)

    initial_B = torch.zeros(N, device=device)
    B_bias = torch.nn.Parameter(initial_B)

    # Optimizer configuration
    optimizer = torch.optim.Adam([
        {'params': [J], 'weight_decay': lambda1},     # Apply lambda1 weight decay to J
        {'params': [B_bias], 'weight_decay': 0.0}    # No weight decay for B_bias
    ], lr=eta)

    noise_size = torch.sqrt(torch.tensor(2 * T * delta_t, device=device))
    X = torch.randn(N, N_model, k + 1, device=device)

    kl_norm = []
    global_step = 0

    # --- 3. Training Loop ---
    for epoch in tqdm(range(n), desc=f"Run {run} Training"):
        for batch in dataloader:
            with torch.no_grad():
                # Data Phase: Calculate statistics from training data
                batch = batch.T  # Shape: (N, batch_size)
                phi_data = torch.tanh(batch)
                h_data = J @ phi_data
                # Adding b_i bias term as per the paper
                x_h_data = batch - h_data - B_bias.unsqueeze(1)
                data_grad_J = (1 / (T * batch.shape[1])) * x_h_data @ phi_data.T

                # Model Phase: PCD (Persistent Contrastive Divergence) Langevin Dynamics
                for j in range(k):
                    tanh_X = torch.tanh(X[:, :, j])
                    h = J @ tanh_X
                    # Force F_i calculation
                    delta_h = h - X[:, :, j] + B_bias.unsqueeze(1)
                    delta_J = J.T @ delta_h
                    X[:, :, j + 1] = (
                            (1 - delta_t) * X[:, :, j] +
                            delta_t * (h + B_bias.unsqueeze(1)) -
                            delta_t * phi_prime(X[:, :, j]) * delta_J +
                            noise_size * torch.randn(N, N_model, device=device)
                    )

                X[:, :, 0] = X[:, :, -1]  # Update the persistent chain
                x_model = X[:, :, -1]
                phi_model = torch.tanh(x_model)
                h_model = J @ phi_model
                x_h_model = x_model - h_model - B_bias.unsqueeze(1)
                model_grad_J = (1 / (T * x_model.shape[1])) * x_h_model @ phi_model.T

            # Gradient Updates
            optimizer.zero_grad()

            # Gradient calculation for J
            J.grad = model_grad_J - data_grad_J

            # --- Core Modification: Zero out the diagonal gradient ---
            # This ensures Adam never updates the diagonal elements
            J.grad.fill_diagonal_(0)

            # Gradient calculation for B_bias
            B_bias.grad = (1 / T) * (x_h_model.mean(dim=1) - x_h_data.mean(dim=1))

            optimizer.step()

            # --- Global Step Counter and Saving Logic ---
            global_step += 1

            if global_step in save_step_dict:
                idx = save_step_dict[global_step]
                # Include run index in the filename to prevent overwriting
                j_path = os.path.join('checkpoints', f'J_run_{run}_idx_{idx}_step_{global_step}.npy')
                b_path = os.path.join('checkpoints', f'B_run_{run}_idx_{idx}_step_{global_step}.npy')

                np.save(j_path, J.detach().cpu().numpy())
                np.save(b_path, B_bias.detach().cpu().numpy())

        # Monitor KL Divergence metrics
        klnorm1 = square_mean_torch(J.grad)
        klnorm2 = square_mean_torch(B_bias.grad)
        kl_norm.append(klnorm1.item())

        if (epoch + 1) % 100 == 0:
            print(f"Run {run} - Epoch {epoch + 1} (Global Step {global_step}): J_grad_norm={klnorm1.item():.6f}, B_grad_norm={klnorm2.item():.6f}")


    # Collect loss/norm curves for the current run
    all_kl_norms.append(kl_norm)


# --- 4. Final Plotting (Compare 5 models) ---
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
for i, norms in enumerate(all_kl_norms):
    plt.plot(norms, label=f'Run {i+1}', alpha=0.7)
plt.title('Total Training Process (All Runs)')
plt.xlabel('Epoch')
plt.ylabel('KL Norm')
plt.legend()

plt.subplot(1, 2, 2)
for i, norms in enumerate(all_kl_norms):
    plt.plot(norms[-30:], label=f'Run {i+1}', alpha=0.7)
plt.title('Last 30 Epochs (All Runs)')
plt.xlabel('Epoch')
plt.legend()

plt.tight_layout()
plt.show()
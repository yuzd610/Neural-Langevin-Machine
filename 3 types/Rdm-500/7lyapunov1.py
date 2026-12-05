import os
import glob
import re
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

# 引入基础配置
try:
    from config import delta_t, N, T
except ImportError:
    delta_t = 0.01
    N = 784
    T = 1.0

# 强制使用 64 位双精度
DTYPE = torch.float64
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device} (Precision: float64 / Double)")


def phi_prime(x):
    return 1.0 - torch.tanh(x) ** 2


# ==========================================
# 1. 读取并排序所有 Checkpoint
# ==========================================
checkpoint_dir = 'checkpoints'
j_files = glob.glob(os.path.join(checkpoint_dir, 'J_*.npy'))

if not j_files:
    raise FileNotFoundError(f"在 {checkpoint_dir} 目录下没有找到任何 J_*.npy 模型权重文件！")

model_data = []
for j_path in j_files:
    b_path = j_path.replace('J_', 'B_')
    if not os.path.exists(b_path):
        continue
    match = re.search(r'step_(\d+)', j_path)
    if match:
        step = int(match.group(1))
        model_data.append((step, j_path, b_path))

model_data.sort(key=lambda x: x[0])
t_ages = [item[0] for item in model_data]
num_models = len(model_data)

print(f"共发现 {num_models} 个不同阶段的模型 checkpoint:")
for step, j_p, _ in model_data:
    print(f"  - Training Age (Step): {step} -> {os.path.basename(j_p)}")

# ==========================================
# 2. 构造 64 位多模型张量
# ==========================================
# J 堆叠为 (M, N, N), B 堆叠为 (M, N, 1)
J_list = [torch.from_numpy(np.load(item[1])).to(dtype=DTYPE) for item in model_data]
B_list = [torch.from_numpy(np.load(item[2])).to(dtype=DTYPE).unsqueeze(1) for item in model_data]

J_batch = torch.stack(J_list, dim=0).to(device)  # (M, N, N)
B_batch = torch.stack(B_list, dim=0).to(device)  # (M, N, 1)

# ==========================================
# 3. 参数与 100 条轨道张量初始化
# ==========================================
num_trajs = 5                 # 每个年龄 100 条独立轨迹 (K = 100)
eps = 1e-7                      # 初始微扰大小 (FP64 安全距离)
renorm_stride = 10              # 每 10 步测量并重整化一次
tau = renorm_stride * delta_t   # 实际重整化时间尺度 tau = 0.1

transient_steps = 100000        # 热化 10 万步
calc_steps = 100000             # 采样 10 万步
total_steps = transient_steps + calc_steps
noise_size = np.sqrt(2.0 * T * delta_t)

# 初始化两条轨道 X1, X2 (Shape: M, N, K) -> 同时容纳 10 个模型、每个模型 100 条独立初值
x1 = torch.randn(num_models, N, num_trajs, device=device, dtype=DTYPE)

# 为每条轨迹独立生成一个沿 N 维度的随机单位扰动向量
rand_v = torch.randn(num_models, N, num_trajs, device=device, dtype=DTYPE)
rand_v = rand_v / torch.norm(rand_v, p=2, dim=1, keepdim=True)
x2 = x1 + eps * rand_v

# 累加器: 记录每个模型、每条轨道的 Lyapunov 指数 (Shape: M, K)
lle_accumulator = torch.zeros(num_models, num_trajs, device=device, dtype=DTYPE)
renorm_count = 0

# ==========================================
# 4. 高维全张量并行动力学演化
# ==========================================
print(f"\n开始动力学演化 (总计 {total_steps} 步, 前 {transient_steps} 步热化)...")
print(f"总并行量: {num_models} ages × {num_trajs} trajectories = {num_models * num_trajs} 轨道对同时演化")

with torch.no_grad():
    for step in tqdm(range(1, total_steps + 1), desc="Computing LLE Ensemble"):
        # 1. 噪声生成：每条轨迹有独立的物理噪声，但每对 (x1, x2) 共享完全相同的噪声
        shared_noise = torch.randn(num_models, N, num_trajs, device=device, dtype=DTYPE)

        # ------------------ 更新轨道 x1 ------------------
        tanh_x1 = torch.tanh(x1)
        # torch.bmm: (M, N, N) @ (M, N, K) -> (M, N, K)
        h1 = torch.bmm(J_batch, tanh_x1)
        delta_h1 = h1 - x1 + B_batch  # B_batch (M, N, 1) 会自动广播至 (M, N, K)
        delta_J1 = torch.bmm(J_batch.transpose(1, 2), delta_h1)

        x1 = (
            (1.0 - delta_t) * x1 +
            delta_t * (h1 + B_batch) -
            delta_t * phi_prime(x1) * delta_J1 +
            noise_size * shared_noise
        )

        # ------------------ 更新轨道 x2 ------------------
        tanh_x2 = torch.tanh(x2)
        h2 = torch.bmm(J_batch, tanh_x2)
        delta_h2 = h2 - x2 + B_batch
        delta_J2 = torch.bmm(J_batch.transpose(1, 2), delta_h2)

        x2 = (
            (1.0 - delta_t) * x2 +
            delta_t * (h2 + B_batch) -
            delta_t * phi_prime(x2) * delta_J2 +
            noise_size * shared_noise
        )

        # ------------------ 测量与重整化 ------------------
        if step % renorm_stride == 0:
            diff = x2 - x1
            # 沿着神经元维度 N (dim=1) 计算距离，保留模型和轨迹维度
            dist = torch.norm(diff, p=2, dim=1, keepdim=True)  # Shape: (M, 1, K)

            if step > transient_steps:
                # 记录瞬时发散率并累加到 (M, K)
                inst_lambda = torch.log(dist.squeeze(1) / eps) / tau
                lle_accumulator += inst_lambda
                renorm_count += 1

            # 沿各自的发散方向重整化回 eps
            x2 = x1 + eps * (diff / (dist + 1e-15))

# ==========================================
# 5. 统计平均值与误差棒
# ==========================================
# 所有轨迹计算出的最终 LLE (Shape: M, K)
final_lle_all = (lle_accumulator / renorm_count).cpu().numpy()

# 沿 100 条轨迹 (axis=1) 求均值与标准差
mean_lle = np.mean(final_lle_all, axis=1)
std_lle = np.std(final_lle_all, axis=1)

print("\n" + "="*55)
print(f"{'Training Age (Step)':<20} | {'Mean LLE (λ)':<16} | {'Std (Error)':<15}")
print("="*55)
for age, m_val, s_val in zip(t_ages, mean_lle, std_lle):
    print(f"{age:<20} | {m_val:<16.5f} | ±{s_val:<15.5f}")
print("="*55)

# 保存完整矩阵数据
np.savez('lle_results_ensemble.npz', 
         t_ages=np.array(t_ages), 
         mean_lle=mean_lle, 
         std_lle=std_lle, 
         raw_lle=final_lle_all)
print("计算数据已保存至 lle_results_ensemble.npz")

# ==========================================
# 6. 绘图 (学术标准 Error Bar + 阴影带)
# ==========================================
plt.figure(figsize=(9, 6), dpi=130)

# 1. 误差棒散点图
plt.errorbar(t_ages, mean_lle, yerr=std_lle, fmt='-o', color='#1f77b4', 
             ecolor='gray', elinewidth=1.5, capsize=4, capthick=1.5, 
             linewidth=2.5, markersize=7, label=f'Mean LLE ({num_trajs} Trajectories)')

# 2. 半透明标准差阴影带 (更直观美观)
plt.fill_between(t_ages, mean_lle - std_lle, mean_lle + std_lle, 
                 color='#1f77b4', alpha=0.2, label='$\pm 1$ Std Band')

# 3. 混沌边界线 (λ = 0)
plt.axhline(0, color='red', linestyle='--', linewidth=1.5, alpha=0.8, label='Chaos Boundary ($\lambda = 0$)')

plt.xscale('log')
plt.title(f'Largest Lyapunov Exponent vs. Training Age (FP64, Ensemble N={num_trajs})', fontsize=14, pad=12)
plt.xlabel('Training Age ($t_{age}$ / Global Step)', fontsize=13)
plt.ylabel('Largest Lyapunov Exponent ($\lambda$)', fontsize=13)
plt.grid(True, which="both", ls="--", alpha=0.4)
plt.legend(fontsize=11, loc='best')

plt.tight_layout()
output_plot = 'LLE_vs_tage_ensemble.png'
plt.savefig(output_plot, dpi=300)
print(f"图像已保存至 {output_plot}")
plt.show()
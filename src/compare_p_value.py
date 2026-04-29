import pandas as pd
from scipy import stats
import numpy as np
import matplotlib.pyplot as plt

# === 1. 读取两个结果文件 ===
baseline_df = pd.read_csv('dice_results_RBFGI.csv')
method_df   = pd.read_csv('dice_results_B_VAE.csv')

# 确保按照 case_no 对齐
merged = pd.merge(baseline_df, method_df, on='case_no', suffixes=('_base', '_method'))
baseline = merged['dice_base']
method = merged['dice_method']

# === 2. 参数 ===
use_paired = False  # True = 配对样本 (ttest_rel), False = 独立样本 (ttest_ind)

# === 3. 基础统计 ===
mean_base, mean_method = baseline.mean(), method.mean()
std_base, std_method = baseline.std(), method.std()
diff = method - baseline

# === 4. T检验 ===
if use_paired:
    t_stat, p_val = stats.ttest_rel(method, baseline)
    test_type = "Paired t-test"
else:
    t_stat, p_val = stats.ttest_ind(method, baseline, equal_var=False)
    test_type = "Independent t-test"

# === 5. 效应量 (Cohen's d) ===
if use_paired:
    cohen_d = diff.mean() / diff.std(ddof=1)
else:
    pooled_std = np.sqrt(((baseline.std(ddof=1) ** 2) + (method.std(ddof=1) ** 2)) / 2)
    cohen_d = (mean_method - mean_base) / pooled_std

# === 6. 置信区间 (仅配对情况下严格意义成立)
confidence = 0.95
n = len(diff)
se = stats.sem(diff)
ci = stats.t.interval(confidence, n - 1, loc=diff.mean(), scale=se)

# === 7. 输出结果 ===
print("====================================")
print(f" Detailed Dice Score Statistical Test ({test_type})")
print("====================================")
print(f"Number of Cases       : {n}")
print("------------------------------------")
print(f"Baseline Mean ± SD    : {mean_base:.4f} ± {std_base:.4f}")
print(f"Method Mean ± SD      : {mean_method:.4f} ± {std_method:.4f}")
print("------------------------------------")
if use_paired:
    print(f"Mean Difference       : {diff.mean():.4f}")
    print(f"95% Confidence Int.   : [{ci[0]:.4f}, {ci[1]:.4f}]")
print(f"T-statistic           : {t_stat:.4f}")
print(f"P-value               : {p_val:.30f}")
print(f"Cohen's d (Effect)    : {cohen_d:.4f}")

if p_val < 0.05:
    print("✅ 差异显著 (p < 0.05)")
else:
    print("⚠️ 差异不显著 (p >= 0.05)")

# === 8. 可视化差异 ===
# plt.figure(figsize=(6, 4))
# plt.scatter(baseline, method, alpha=0.7, label='Cases')
# plt.plot([0, 1], [0, 1], 'r--', label='y=x')
# plt.xlabel('Baseline Dice (RBFGI)')
# plt.ylabel('Method Dice (B_VAE)')
# plt.title('Per-Case Dice Comparison')
# plt.legend()
# plt.grid(True)
# plt.tight_layout()
# plt.show()
#
# plt.figure(figsize=(6, 4))
# plt.boxplot([baseline, method, diff],
#             labels=['Baseline', 'Method', 'Difference'],
#             patch_artist=True)
# plt.title('Dice Score Distribution')
# plt.ylabel('Dice')
# plt.grid(True)
# plt.tight_layout()
# plt.show()

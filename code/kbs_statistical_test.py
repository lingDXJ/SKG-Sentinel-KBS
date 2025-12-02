"""
Statistical test script for KBS submission
No dependency on Orange.graph_ranks
"""
import numpy as np
import pandas as pd
import scipy.stats as stats
import scikit_posthocs as sp
import matplotlib.pyplot as plt
from matplotlib import rc
from math import sqrt
from itertools import combinations

rc('font', family='Times New Roman', size=11)

METHODS = ['BERT', 'RoBERTa', 'DeBERTa', 'MulCoT-KD', 'P-RMF', 'MVCP', 'RAFT', 'SKG-Sentinel']
DATASETS = ['MOSI', 'MOSEI', 'E-com']

F1_SCORES = np.array([
    [75.2, 76.8, 77.4, 78.1, 77.9, 78.3, 78.5, 81.7],
    [78.3, 79.1, 79.6, 80.2, 80.0, 80.5, 80.7, 83.2],
    [80.1, 81.0, 81.5, 82.0, 81.8, 82.3, 82.6, 85.4]
])

df = pd.DataFrame(F1_SCORES, columns=METHODS, index=DATASETS)

# ---------- Friedman test ----------
avg_ranks = df.rank(axis=1, ascending=False).mean(axis=0)
chi2, p_friedman = stats.friedmanchisquare(*[df[m].values for m in METHODS])
print(f'Friedman chi2={chi2:.3f}, p={p_friedman:.2e}')

# ---------- Nemenyi post-hoc ----------
p_vals = sp.posthoc_nemenyi_friedman(F1_SCORES)
p_vals.index = p_vals.columns = METHODS
print('\nNemenyi p-value matrix:')
print(p_vals.round(4))

# ---------- 输出 LaTeX 表 ----------
rank_tbl = avg_ranks.reset_index()
rank_tbl.columns = ['Method', 'Avg Rank']
rank_tbl['Friedman p'] = [f'{p_friedman:.2e}' if i == 0 else '' for i in range(len(rank_tbl))]
rank_tbl.to_latex('friedman_table.tex', index=False, float_format='%.2f')
print('\n>>> friedman_table.tex generated.')

# ---------- 计算 Critical Difference (CD) ----------
k = len(METHODS)
N = len(DATASETS)
q_alpha = 3.314  # for k=8, alpha=0.05 (Nemenyi)
cd = q_alpha * sqrt(k * (k + 1) / (6.0 * N))
print(f"Critical Difference (CD): {cd:.3f}")

# ---------- 绘制 CD 图 ----------
sorted_methods = avg_ranks.sort_values()
x = np.arange(len(sorted_methods))

plt.figure(figsize=(10, 2))
plt.hlines(1, min(sorted_methods) - 0.5, max(sorted_methods) + 0.5, color="k")
for i, (method, rank) in enumerate(sorted_methods.items()):
    plt.plot(rank, 1, 'o', markersize=8, label=method)
    plt.text(rank, 1.05, method, rotation=45, ha='center', va='bottom')

plt.xlabel("Average Rank (Lower = Better)")
plt.title("Critical Difference Diagram (Nemenyi)")
plt.xlim(min(sorted_methods) - 0.5, max(sorted_methods) + 0.5)
plt.tight_layout()
plt.savefig("nemenyi_cd.png", dpi=300)
plt.close()
print(">>> nemenyi_cd.png generated (matplotlib version).")

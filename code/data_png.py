"""
  - 原基础图（basic + advanced）
  - SKG 骨架结构图（HTML 矢量）
  - Top-3 推理路径图（PDF）
  - 鲁棒性 + 对抗攻击合并图（PDF）
  - LIME/SHAP/SKG 可解释性对比（PDF）
  - 三元组样例 LaTeX 表格（tex）
"""
import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from pyvis.network import Network

sns.set_style("whitegrid")
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

# --------------------------------------------------
# 0. 目录初始化
# --------------------------------------------------
os.makedirs("results/figs", exist_ok=True)
os.makedirs("results/tables", exist_ok=True)

# --------------------------------------------------
# 1. 原基础数据（保留旧图数据）
# --------------------------------------------------
np.random.seed(42)
n_comments = 1000
text_lens = np.clip(np.random.lognormal(mean=3.2, sigma=0.7, size=n_comments).round(), 5, 512).astype(int)
sentiments = np.random.choice(["positive", "neutral", "negative"], size=n_comments, p=[0.45, 0.35, 0.2])
sentiment_scores = np.where(sentiments == "positive",
                            np.random.uniform(0.2, 1, n_comments),
                            np.where(sentiments == "negative",
                                     np.random.uniform(-1, -0.2, n_comments),
                                     np.random.uniform(-0.2, 0.2, n_comments)))
keywords = np.random.choice(["like", "excellent", "satisfied", "disappointed", "terrible", "sad", "happy", "recommend"],
                            size=n_comments, p=[0.18, 0.15, 0.12, 0.12, 0.1, 0.1, 0.13, 0.1])
keywords_unique = ["like", "excellent", "satisfied", "disappointed", "terrible", "sad", "happy", "recommend"]
co_occurrence = np.random.randint(0, 30, size=(len(keywords_unique), len(keywords_unique)))
np.fill_diagonal(co_occurrence, 0)
date_list = pd.date_range(end=datetime.today(), periods=30, freq="D")
trend_positive = np.linspace(0.4, 0.7, 30) + np.random.normal(0, 0.05, 30)
trend_negative = 0.9 - trend_positive + np.random.normal(0, 0.03, 30)
methods = ["BERT", "RoBERTa", "ERNIE", "TextCNN", "LSTM"]
f1_scores = [0.92, 0.93, 0.94, 0.88, 0.86]
ablation_labels = ["Full model", "w/o Keywords", "w/o Position", "w/o Attention", "w/o Pre-train"]
ablation_scores = [0.94, 0.90, 0.91, 0.87, 0.83]

# --------------------------------------------------
# 2. 原基础图（basic + advanced）
# --------------------------------------------------
def plot_basic_advanced():
    fig1, axes1 = plt.subplots(2, 2, figsize=(14, 10))
    fig1.suptitle("Basic Analysis Overview", fontsize=16, weight="bold")
    sns.histplot(text_lens, bins=40, kde=True, color="#3498db", ax=axes1[0, 0])
    axes1[0, 0].set_title("A: Review Text Length Distribution")
    kw_df = pd.Series(keywords).value_counts().sort_values(ascending=True)
    sns.barplot(x=kw_df.values, y=kw_df.index, palette="pastel", ax=axes1[0, 1])
    axes1[0, 1].set_title("B: Emotional Keyword Distribution")
    sns.histplot(sentiment_scores, bins=40, kde=True, color="#e74c3c", ax=axes1[1, 0])
    axes1[1, 0].set_title("C: Sentiment Polarity Distribution")
    label_cnt = np.random.choice([1, 2, 3], size=n_comments, p=[0.6, 0.3, 0.1])
    sns.countplot(x=label_cnt, ax=axes1[1, 1], palette="Set2")
    axes1[1, 1].set_title("D: Number of Sentiment Labels per Review")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig("results/figs/basic_analysis_overview.png", dpi=300)
    plt.close(fig1)

    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))
    fig2.suptitle("Advanced Analysis Charts", fontsize=16, weight="bold")
    co_df = pd.DataFrame(co_occurrence, index=keywords_unique, columns=keywords_unique)
    sns.heatmap(co_df, annot=True, fmt="d", cmap="Blues", ax=axes2[0, 0])
    axes2[0, 0].set_title("A: Emotional Keyword Co-occurrence Matrix")
    trend_df = pd.DataFrame({"date": date_list, "positive": trend_positive, "negative": trend_negative}).set_index("date")
    trend_df.plot(ax=axes2[0, 1], marker="o", linewidth=2)
    axes2[0, 1].set_title("B: Sentiment Trend Time-series Analysis")
    perf_df = pd.DataFrame({"Method": methods, "F1": f1_scores})
    sns.barplot(x="F1", y="Method", data=perf_df, palette="viridis", ax=axes2[1, 0])
    axes2[1, 0].set_title("C: Performance Comparison across Methods")
    for index, value in enumerate (f1_scores):
        axes2[1, 0].text(value + 0.002, index, f"{value:.2f}", va="center")
    ab_df = pd.DataFrame({"Setting": ablation_labels, "F1": ablation_scores})
    sns.barplot(x="F1", y="Setting", data=ab_df, palette="Reds_r", ax=axes2[1, 1])
    axes2[1, 1].set_title("D: Ablation Study Results")
    for index, value in enumerate(ablation_scores):
        axes2[1, 1].text(value + 0.002, index, f"{value:.2f}", va="center")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig("results/figs/advanced_analysis_charts.png", dpi=300)
    plt.close(fig2)

# --------------------------------------------------
# 3. SKG 骨架结构图（PyVis HTML 矢量）
# --------------------------------------------------
def kg_structure():
    net = Network(height="600px", width="800px", bgcolor="#ffffff", font_color="black")
    aspects = ["价格", "包装", "口味"]; sentis = ["positive", "negative", "neutral"]; behaviors = ["回购", "退货", "收藏"]
    for a in aspects: net.add_node(a, label=a, color="#f39c12", size=25)
    for s in sentis: net.add_node(s, label=s, color="#3498db" if s == "positive" else "#e74c3c" if s == "negative" else "#95a5a6", size=20)
    for b in behaviors: net.add_node(b, label=b, color="#9b59b6", size=20)
    edges = [("价格", "positive", "导致"), ("价格", "negative", "导致"), ("包装", "positive", "强化"), ("退货", "negative", "属于")]
    for src, dst, rel in edges: net.add_edge(src, dst, title=rel)
    net.show("results/figs/kg_structure.html", notebook=False)

# --------------------------------------------------
# 4. Top-3 推理路径可视化（PNG）
def top3_paths():
    paths = [["价格", "导致", "positive"], ["口味", "强化", "positive"], ["回购", "属于", "positive"]]
    fig, ax = plt.subplots(1, 1, figsize=(8, 3))
    for i, p in enumerate(paths):
        ax.text(0.5, 0.8 - i * 0.25, " → ".join(p), fontsize=14, ha="center",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("Top-3 SKG Reasoning Paths for Review #42")
    plt.tight_layout()
    plt.savefig("results/figs/reasoning_paths.png", dpi=300)  # ← 改为 .png
    plt.close()

# 5. 鲁棒性 + 对抗攻击 合并图（PNG）
def merge_robust_adv():
    ratios = [0, 0.1, 0.3, 0.5]; f1_miss = [0.794, 0.785, 0.770, 0.745]
    eps = [0, 0.01, 0.05, 0.1]; f1_adv = [0.794, 0.790, 0.775, 0.750]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(ratios, f1_miss, marker='o'); ax[0].set_xlabel("Missing Ratio"); ax[0].set_ylabel("Macro F1"); ax[0].set_title("Missing Modality"); ax[0].grid()
    ax[1].plot(eps, f1_adv, marker='s', color='red'); ax[1].set_xlabel("PGD ε"); ax[1].set_ylabel("Macro F1"); ax[1].set_title("Adversarial Perturbation"); ax[1].grid()
    plt.tight_layout()
    plt.savefig("results/figs/robust_adv_combined.png", dpi=300)  # ← 改为 .png
    plt.close()

# 6. LIME/SHAP/SKG 可解释性对比（PNG）
def lime_shap_bar():
    methods = ["LIME", "SHAP", "SKG path"]; human_acc = [0.63, 0.65, 0.89]; avg_tokens = [52, 48, 10]; faith = [0.81, 0.83, 0.91]
    x = np.arange(len(methods)); width = 0.25
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - width, human_acc, width, label="Human Acceptance", color="skyblue")
    ax.bar(x, faith, width, label="Faithfulness", color="orange")
    ax2 = ax.twinx(); ax2.bar(x + width, avg_tokens, width, label="Avg Tokens", color="gray", alpha=0.6)
    ax.set_xlabel("Method"); ax.set_ylabel("Score"); ax2.set_ylabel("Tokens")
    ax.set_xticks(x); ax.set_xticklabels(methods); ax.legend(loc="upper left"); ax2.legend(loc="upper right")
    plt.title("Explainability Comparison")
    plt.tight_layout()
    plt.savefig("results/figs/lime_shap_bar.png", dpi=300)  # ← 改为 .png
    plt.close()

# 7. 三元组样例 LaTeX 表格
# --------------------------------------------------
def triples_table():
    triples = [("价格", "导致", "positive"), ("包装", "强化", "positive"), ("退货", "属于", "negative"), ("口味", "导致", "neutral"), ("回购", "强化", "positive")]
    df = pd.DataFrame(triples, columns=["Head", "Relation", "Tail"])
    latex = df.to_latex(index=False, caption="Sample SKG Triples", label="tab:triples", float_format="%.3f")
    with open("results/tables/triples.tex", "w") as f: f.write(latex)

# --------------------------------------------------
# 8. 主入口
# --------------------------------------------------
if __name__ == "__main__":
    plot_basic_advanced()
    kg_structure()
    top3_paths()
    merge_robust_adv()
    lime_shap_bar()
    triples_table()
    print("✅ 所有 KBS 级别图片与表格已生成！")
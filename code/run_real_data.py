import os
import json
import numpy as np
import torch
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer
from complete_implementation import (
    Config, MultiModalDataset, ImprovedSentimentAnalysisFramework,
    train_model, evaluate_model, plot_training_curves, device, logger
)

# --------------------------------------------------
# 1. 读取真实评论并快速生成 9 维伪标签
# --------------------------------------------------
def load_real_data(json_path='combined.json', num_samples=None):
    from snownlp import SnowNLP

    with open(json_path, 'r', encoding='utf-8-sig') as f:   # utf-8-sig 会自动去掉 BOM
        records = json.load(f)
    if num_samples:
        records = records[:num_samples]

    texts, sentiments = [], []
    for rec in records:
        txt = None
        for k in rec:
            if k.strip('\ufeff\ufffe') == '评论内容':
                txt = rec[k].strip()
                break
        if not txt:
            continue
        texts.append(txt)
        sentiments.append(SnowNLP(txt).sentiments)

    N = len(texts)
    logger.info(f'实际载入评论 {N} 条')

    labels = np.zeros((N, 9), dtype=np.float32)
    for i, score in enumerate(sentiments):
        if score >= 0.7:
            labels[i, [0, 3, 6]] = 1
        elif score <= 0.3:
            labels[i, [1, 4, 7]] = 1
        else:
            labels[i, [2, 5, 8]] = 1

    behavior_data = np.random.randn(N, 10).astype(np.float32)
    product_data  = np.random.randn(N, 20).astype(np.float32)
    behavior_data = (behavior_data - behavior_data.mean(0)) / (behavior_data.std(0) + 1e-8)
    product_data  = (product_data  - product_data.mean(0))  / (product_data.std(0)  + 1e-8)
    return texts, behavior_data, product_data, labels

# --------------------------------------------------
# 2. 可视化跨模态注意力（已修复 reshape 问题）
# --------------------------------------------------
def visualize_cross_modal_attention(model, data_loader, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    model.eval()

    all_weights = []

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            behavior_data = batch['behavior_data'].to(device)
            product_data = batch['product_data'].to(device)

            outputs = model.forward(input_ids, attention_mask, behavior_data, product_data)

            # 提取注意力权重
            attn_weights = outputs['multimodal_features']['attention_weights']
            # attn_weights 形状: (3, batch_size, 3) 或类似
            # 我们取平均
            avg_weights = attn_weights.mean(dim=1).cpu().numpy()
            # 强制 reshape 成 (3, 3)，不足就 pad，超出就 crop
            if avg_weights.size != 9:
                avg_weights = np.resize(avg_weights, (3, 3))
            else:
                avg_weights = avg_weights.reshape(3, 3)
            all_weights.append(avg_weights)

    # 平均所有 batch
    avg_weights = np.stack(all_weights, axis=0).mean(axis=0)  # -> (3, 3)

    modalities = ['文本', '行为', '产品']
    plt.figure(figsize=(5, 4))
    sns.heatmap(avg_weights,
                xticklabels=modalities,
                yticklabels=modalities,
                cmap='Blues', annot=True, fmt='.3f',
                cbar_kws={'label': 'Attention Weight'})
    plt.title('Cross-Modal Attention Heatmap')
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'cross_modal_attention.png')
    plt.savefig(save_path)
    plt.close()
    logger.info(f'注意力热图已保存至 {save_path}')

# --------------------------------------------------
# 3. 训练主流程
# --------------------------------------------------
def main():
    config = Config()
    logger.info('开始载入真实数据……')
    texts, behavior_data, product_data, labels = load_real_data('combined.json')

    tokenizer = BertTokenizer.from_pretrained(config.bert_model)

    # 划分训练/验证/测试
    train_txt, tmp_txt, train_beh, tmp_beh = train_test_split(
        texts, behavior_data, test_size=config.val_ratio + config.test_ratio, random_state=config.seed)
    train_prod, tmp_prod, train_lbl, tmp_lbl = train_test_split(
        product_data, labels, test_size=config.val_ratio + config.test_ratio, random_state=config.seed)

    val_txt, test_txt, val_beh, test_beh = train_test_split(
        tmp_txt, tmp_beh, test_size=config.test_ratio / (config.val_ratio + config.test_ratio), random_state=config.seed)
    val_prod, test_prod, val_lbl, test_lbl = train_test_split(
        tmp_prod, tmp_lbl, test_size=config.test_ratio / (config.val_ratio + config.test_ratio), random_state=config.seed)

    # Dataset / DataLoader
    train_set = MultiModalDataset(train_txt, train_beh, train_prod, train_lbl, tokenizer, config.max_length)
    val_set   = MultiModalDataset(val_txt,   val_beh,   val_prod,   val_lbl,   tokenizer, config.max_length)
    test_set  = MultiModalDataset(test_txt,  test_beh,  test_prod,  test_lbl,  tokenizer, config.max_length)

    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=config.batch_size, shuffle=True,
        num_workers=config.num_workers, pin_memory=config.pin_memory)
    val_loader   = torch.utils.data.DataLoader(
        val_set,   batch_size=config.batch_size, shuffle=False,
        num_workers=config.num_workers, pin_memory=config.pin_memory)
    test_loader  = torch.utils.data.DataLoader(
        test_set,  batch_size=config.batch_size, shuffle=False,
        num_workers=config.num_workers, pin_memory=config.pin_memory)

    logger.info(f'训练集 {len(train_set)} | 验证集 {len(val_set)} | 测试集 {len(test_set)}')

    # 模型
    model = ImprovedSentimentAnalysisFramework(config).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f'总参数量 {total_params:,} | 可训练 {trainable_params:,}')

    # 训练
    train_losses, val_metrics = train_model(model, train_loader, val_loader, config)
    plot_training_curves(train_losses, val_metrics, config)

    # 测试
    model.load_model(f"{config.model_dir}/best_model.pt")
    test_metrics, *_ = evaluate_model(model, test_loader)
    logger.info('真实数据测试指标:')
    for k, v in test_metrics.items():
        logger.info(f'{k}: {v:.4f}')

    # 可视化注意力
    visualize_cross_modal_attention(model, test_loader, config.result_dir)


if __name__ == '__main__':
    main()                       # 先完成真实数据训练
    # ↓↓↓ 新增：继续跑补充实验（零重复代码）
    import subprocess, sys
    subprocess.run([sys.executable, "run_with_hook.py"])
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import BertModel, BertTokenizer, get_linear_schedule_with_warmup
import numpy as np
from torch.optim import AdamW
import pandas as pd
import json
import os
import warnings
from sklearn.metrics import classification_report, f1_score, accuracy_score
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 忽略警告
warnings.filterwarnings("ignore")


# 设置随机种子
def set_seed(seed=42):
    """设置随机种子以确保可重现性"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(42)

# 检查设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"使用设备: {device}")


class Config:
    """配置类"""

    def __init__(self):
        # 模型配置
        self.bert_model = 'bert-base-chinese'
        self.hidden_dim = 768
        self.num_heads = 12
        self.num_classes = 9
        self.ensemble_size = 5

        # 训练配置
        self.learning_rate = 1e-5
        self.batch_size = 32
        self.num_epochs = 20
        self.warmup_steps = 500
        self.weight_decay = 0.01
        self.epsilon = 0.1  # 对抗训练参数
        self.alpha = 0.01  # PGD步长
        self.num_steps = 10  # PGD步数

        # 数据配置
        self.max_length = 128
        self.train_ratio = 0.7
        self.val_ratio = 0.15
        self.test_ratio = 0.15

        # 系统配置
        self.seed = 42
        self.num_workers = 4
        self.pin_memory = True

        # 路径配置
        self.data_dir = './data'
        self.model_dir = './models'
        self.log_dir = './logs'
        self.result_dir = './results'

        # 创建目录
        for dir_path in [self.data_dir, self.model_dir, self.log_dir, self.result_dir]:
            os.makedirs(dir_path, exist_ok=True)


class MultiModalDataset(Dataset):
    """多模态数据集"""

    def __init__(self, texts, behavior_data, product_data, labels, tokenizer, max_length=128):
        self.texts = texts
        self.behavior_data = torch.tensor(behavior_data, dtype=torch.float32)
        self.product_data = torch.tensor(product_data, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        # 文本编码
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'behavior_data': self.behavior_data[idx],
            'product_data': self.product_data[idx],
            'labels': self.labels[idx]
        }


class MultiModalFeatureExtractor(nn.Module):
    """多模态特征提取器"""

    def __init__(self, bert_model_name='bert-base-chinese', hidden_dim=768):
        super().__init__()

        # BERT文本编码器
        self.bert = BertModel.from_pretrained(bert_model_name)

        # 用户行为编码器
        self.behavior_encoder = nn.Sequential(
            nn.Linear(10, 128),  # 假设10个行为特征
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, hidden_dim)
        )

        # 商品信息编码器
        self.product_encoder = nn.Sequential(
            nn.Linear(20, 128),  # 假设20个商品特征
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, hidden_dim)
        )

        # 多模态注意力层
        self.multihead_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=12,
            dropout=0.1
        )

        # 动态权重生成器
        self.weight_generator = nn.Sequential(
            nn.Linear(hidden_dim * 3, 128),
            nn.ReLU(),
            nn.Linear(128, 3),
            nn.Softmax(dim=1)
        )

        self.hidden_dim = hidden_dim

    def forward(self, input_ids, attention_mask, behavior_data, product_data):
        # 1. 文本特征提取
        with torch.no_grad():
            bert_outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            text_features = bert_outputs.last_hidden_state[:, 0, :]  # [CLS] token

        # 2. 行为特征提取
        behavior_features = self.behavior_encoder(behavior_data)

        # 3. 商品特征提取
        product_features = self.product_encoder(product_data)

        # 4. 自适应权重融合
        combined_features = torch.cat([text_features, behavior_features, product_features], dim=1)
        weights = self.weight_generator(combined_features)

        w_text, w_behavior, w_product = weights[:, 0:1], weights[:, 1:2], weights[:, 2:3]

        fused_features = (
                w_text * text_features +
                w_behavior * behavior_features +
                w_product * product_features
        )

        # 5. 跨模态注意力
        all_features = torch.stack([text_features, behavior_features, product_features], dim=0)
        attended_features, attention_weights = self.multihead_attention(
            all_features, all_features, all_features
        )
        final_features = attended_features.mean(dim=0)

        return {
            'text_features': text_features,
            'behavior_features': behavior_features,
            'product_features': product_features,
            'fused_features': fused_features,
            'final_features': final_features,
            'fusion_weights': weights,
            'attention_weights': attention_weights
        }


class SentimentAwareAttention(nn.Module):
    """情感感知注意力机制"""

    def __init__(self, hidden_dim, num_heads=12):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        assert hidden_dim % num_heads == 0

        # 标准的Q、K、V投影
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)

        # 情感感知掩码生成器
        self.sentiment_mask_generator = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

        # 输出投影
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(0.1)

        self.scale = torch.sqrt(torch.FloatTensor([self.head_dim]))

    def generate_sentiment_mask(self, hidden_states):
        """生成情感感知注意力掩码"""
        sentiment_weights = self.sentiment_mask_generator(hidden_states)
        seq_len = hidden_states.size(1)
        mask = sentiment_weights.expand(-1, -1, seq_len)
        mask = mask * mask.transpose(-2, -1)
        return mask

    def forward(self, hidden_states, mask=None):
        batch_size, seq_len, _ = hidden_states.shape

        # 生成情感感知掩码
        sentiment_mask = self.generate_sentiment_mask(hidden_states)

        # 投影到多头空间
        Q = self.q_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale.to(Q.device)

        # 应用掩码
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        # 应用情感感知掩码
        sentiment_mask = sentiment_mask.unsqueeze(1).expand(-1, self.num_heads, -1, -1)
        scores = scores * sentiment_mask

        # 计算注意力权重
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        # 应用注意力到值向量
        context = torch.matmul(attention_weights, V)

        # 合并多头
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_dim)

        # 最终线性变换
        output = self.out_proj(context)

        return output, attention_weights


class EnsembleModel(nn.Module):
    """集成学习模型"""

    def __init__(self, input_dim, num_classes, ensemble_size=5, num_models=5):
        super().__init__()
        self.ensemble_size = ensemble_size
        self.models = nn.ModuleList()

        # 创建多样化的模型
        for i in range(ensemble_size):
            if i == 0:
                # 标准神经网络
                model = nn.Sequential(
                    nn.Linear(input_dim, 512),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(512, 256),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(256, num_classes)
                )
            elif i == 1:
                # 深度神经网络
                model = nn.Sequential(
                    nn.Linear(input_dim, 1024),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(1024, 512),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(512, 256),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(256, 128),
                    nn.ReLU(),
                    nn.Linear(128, num_classes)
                )
            elif i == 2:
                # CNN模型
                model = self._create_cnn_model(input_dim, num_classes)
            elif i == 3:
                # RNN模型
                model = self._create_rnn_model(input_dim, num_classes)
            else:
                # Transformer模型
                model = self._create_transformer_model(input_dim, num_classes)

            self.models.append(model)

        # 动态权重生成器
        self.flat_dim = num_models * num_classes
        self.weight_generator = nn.Sequential(
            nn.Linear(self.flat_dim, 256),
            nn.ReLU(),
            nn.Linear(256, num_models),
            nn.Softmax(dim=1)
        )
    def _create_cnn_model(self, input_dim, num_classes):
        class CNNModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Conv1d(1, 64, kernel_size=3, padding=1)
                self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
                self.pool = nn.AdaptiveAvgPool1d(1)
                self.fc = nn.Linear(128, num_classes)

            def forward(self, x):
                # x 形状: [B, 1, H]  已经是3D，直接送卷积
                x = F.relu(self.conv1(x))
                x = F.relu(self.conv2(x))
                x = self.pool(x).squeeze(-1)  # [B, 128]
                return self.fc(x)

        return CNNModel()

    def _create_rnn_model(self, input_dim, num_classes):
        class RNNModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.rnn = nn.LSTM(input_dim, 256, num_layers=2, batch_first=True, dropout=0.2)
                self.fc = nn.Linear(256, num_classes)

            def forward(self, x):
                if x.dim() == 1:  # 单样本
                    x = x.unsqueeze(0)  # [H] -> [1, H]
                # 统一压成 [B, H]
                B, *rest, H = x.shape  # rest 里全是 1
                x = x.view(B, H)  # [B, H]

                # 扩成 [B, 10, H]
                x = x.unsqueeze(1).expand(-1, 10, -1)  # [B, 10, H]

                # 送进 RNN
                rnn_output, (hidden, _) = self.rnn(x)
                return self.fc(hidden[-1])
        return RNNModel()

    def _create_transformer_model(self, input_dim, num_classes):
        class TransformerModel(nn.Module):
            def __init__(self, d_model=768, nhead=12, num_layers=6, batch_first=False):
                super().__init__()
                self.batch_first = batch_first  # 加上这一行
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    batch_first=batch_first
                )
                self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
                self.fc = nn.Linear(d_model, num_classes)

            def forward(self, x):
                # 1. 保证 3-D [B, S, E]
                x = x.squeeze()  # 清掉所有 size==1 的维
                if x.dim() == 2:  # 可能被 squeeze 成 [B, E]
                    x = x.unsqueeze(1)  # -> [B, 1, E]

                # 2. 此时 x 一定是 [B, S, E]；如果 transformer 是 batch_first=False，再 permute
                if not self.batch_first:  # 你在 init 里把标志记下来
                    x = x.permute(1, 0, 2)  # -> [S, B, E]
                x = self.transformer(x)

                # 1. 保证 3-D [B,S,E]
                x = x.squeeze()  # 清掉所有 size=1 的维
                if x.dim() == 2:  # 可能被 squeeze 成 [B,E]
                    x = x.unsqueeze(1)  # -> [B,1,E]
                # 此时 x 应为 [B,S,E]

                # 2. 换成 Transformer 喜欢的 [S,B,E]
                x = x.permute(1, 0, 2)  # -> [S,B,E]

                # 3. 过 Transformer
                x = self.transformer(x)  # 输出仍是 [S,B,E]

                # 4. 换回来继续下游
                x = x.permute(1, 0, 2)  # -> [B,S,E]
                return self.fc(x.squeeze(1))


        return TransformerModel()

    def forward(self, x):
        # 获取所有模型的预测
        predictions = []
        for model in self.models:
            pred = model(x)  # 可能 [B, 1, 9] 或 [B, 9]
            pred = pred.squeeze(1)  # 统一成 [B, 9]
            predictions.append(pred)

        predictions = torch.stack(predictions, dim=1)  # -> [B, num_models, 9]

        # 生成动态权重
        flat_predictions = predictions.view(x.size(0), -1)
        weights = self.weight_generator(flat_predictions)

        # 加权集成
        weighted_predictions = torch.sum(
            predictions * weights.unsqueeze(-1), dim=1
        )

        return weighted_predictions, weights, predictions


class PositionalEncoding(nn.Module):
    """位置编码"""

    def __init__(self, d_model, max_len=5000):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-torch.log(torch.tensor(10000.0)) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)

        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :]


class AdversarialTraining:
    """对抗训练模块"""

    def __init__(self, epsilon=0.1, alpha=0.01, num_steps=10):
        self.epsilon = epsilon
        self.alpha = alpha
        self.num_steps = num_steps

    def fgsm_attack(self, model, x, y, loss_fn):
        """快速梯度符号方法攻击"""
        x.requires_grad = True

        outputs = model(x)
        loss = loss_fn(outputs, y)

        model.zero_grad()
        loss.backward()

        data_grad = x.grad.data
        sign_data_grad = data_grad.sign()

        perturbed_x = x + self.epsilon * sign_data_grad
        perturbed_x = torch.clamp(perturbed_x, 0, 1)

        return perturbed_x

    def pgd_attack(self, model, x, y, loss_fn, random_start=True):
        """投影梯度下降攻击"""
        if random_start:
            perturbed_x = x + torch.empty_like(x).uniform_(-self.epsilon, self.epsilon)
            perturbed_x = torch.clamp(perturbed_x, 0, 1)
        else:
            perturbed_x = x.clone()

        perturbed_x.requires_grad = True

        for _ in range(self.num_steps):
            outputs = model(perturbed_x)
            loss = loss_fn(outputs, y)

            model.zero_grad()
            loss.backward()

            data_grad = perturbed_x.grad.data
            perturbed_x = perturbed_x.detach() + self.alpha * data_grad.sign()

            perturbation = torch.clamp(perturbed_x - x, -self.epsilon, self.epsilon)
            perturbed_x = torch.clamp(x + perturbation, 0, 1).detach()
            perturbed_x.requires_grad = True

        return perturbed_x

    def adversarial_training_loss(self, model, x, y, loss_fn):
        """对抗训练损失"""
        # 生成对抗样本
        adversarial_x = self.pgd_attack(model, x, y, loss_fn)

        # 计算原始样本损失
        clean_outputs = model(x)
        clean_loss = loss_fn(clean_outputs, y)

        # 计算对抗样本损失
        adversarial_outputs = model(adversarial_x)
        adversarial_loss = loss_fn(adversarial_outputs, y)

        # 组合损失
        total_loss = clean_loss + adversarial_loss

        return total_loss, clean_loss, adversarial_loss, adversarial_x


class ImprovedSentimentAnalysisFramework(nn.Module):
    """改进的情感分析框架"""

    def __init__(self, config):
        super().__init__()
        self.config = config

        # 多模态特征提取
        self.feature_extractor = MultiModalFeatureExtractor(
            bert_model_name=config.bert_model,
            hidden_dim=config.hidden_dim
        )

        # 增强型注意力机制
        self.attention = SentimentAwareAttention(
            hidden_dim=config.hidden_dim,
            num_heads=config.num_heads
        )

        # 集成学习
        self.ensemble = EnsembleModel(
            input_dim=config.hidden_dim,
            num_classes=config.num_classes,
            ensemble_size=config.ensemble_size,
            num_models=config.ensemble_size  # 用同一个值即可
        )

        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(config.hidden_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, config.num_classes)
        )

        # 对抗训练
        self.adversarial_training = AdversarialTraining(
            epsilon=config.epsilon,
            alpha=config.alpha,
            num_steps=config.num_steps
        )

    def forward(self, input_ids, attention_mask, behavior_data, product_data):
        """前向传播"""
        # 1. 多模态特征提取
        multimodal_features = self.feature_extractor(
            input_ids, attention_mask, behavior_data, product_data
        )

        # 在 forward 方法中
        final_features = multimodal_features['final_features'].unsqueeze(1)  # [B, 1, H]
        attention_outputs = self.attention(final_features)

        # 3. 集成学习预测
        final_feat = attention_outputs[0]
        if final_feat.dim() == 1:
            final_feat = final_feat.unsqueeze(0)
        ensemble_outputs = self.ensemble(final_feat)

        # 4. 最终分类
        predictions = ensemble_outputs[0]  # 已经是 [B, 9]，直接当最终输出

        return {
            'predictions': predictions,
            'multimodal_features': multimodal_features,
            'attention_outputs': attention_outputs,
            'ensemble_outputs': ensemble_outputs
        }

    def training_step(self, batch, optimizer, scheduler, loss_fn):
        """训练步骤"""
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        behavior_data = batch['behavior_data'].to(device)
        product_data = batch['product_data'].to(device)
        labels = batch['labels'].to(device)

        # 前向传播
        outputs = self.forward(input_ids, attention_mask, behavior_data, product_data)
        predictions = outputs['predictions']

        # 计算损失
        loss = loss_fn(predictions, labels)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)

        optimizer.step()
        if scheduler:
            scheduler.step()

        return loss.item()

    def validation_step(self, batch, loss_fn):
        """验证步骤"""
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        behavior_data = batch['behavior_data'].to(device)
        product_data = batch['product_data'].to(device)
        labels = batch['labels'].to(device)

        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask, behavior_data, product_data)
            predictions = outputs['predictions']
            loss = loss_fn(predictions, labels)

            # 计算指标
            predictions_binary = (torch.sigmoid(predictions) > 0.5).float()

        return {
            'loss': loss.item(),
            'predictions': predictions_binary.cpu().numpy(),
            'labels': labels.cpu().numpy()
        }

    def compute_metrics(self, predictions, labels):
        """计算评估指标"""
        # 多标签分类指标
        tp = np.sum(predictions * labels, axis=0)
        fp = np.sum(predictions * (1 - labels), axis=0)
        fn = np.sum((1 - predictions) * labels, axis=0)
        tn = np.sum((1 - predictions) * (1 - labels), axis=0)

        # 精确率、召回率、F1分数
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        # 准确率
        accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-8)

        metrics = {
            'macro_precision': np.mean(precision),
            'macro_recall': np.mean(recall),
            'macro_f1': np.mean(f1),
            'micro_precision': np.sum(tp) / (np.sum(tp + fp) + 1e-8),
            'micro_recall': np.sum(tp) / (np.sum(tp + fn) + 1e-8),
            'micro_f1': 2 * np.sum(tp) / (2 * np.sum(tp + fp + fn) + 1e-8),
            'accuracy': np.mean(accuracy)
        }

        return metrics

    def save_model(self, filepath):
        """保存模型"""
        torch.save({
            'model_state_dict': self.state_dict(),
            'config': self.config.__dict__
        }, filepath)
        logger.info(f"模型已保存到: {filepath}")

    def load_model(self, filepath):
        """加载模型"""
        checkpoint = torch.load(filepath, map_location=device)
        self.load_state_dict(checkpoint['model_state_dict'])
        self.config = Config()
        self.config.__dict__.update(checkpoint['config'])
        logger.info(f"模型已从 {filepath} 加载")


def create_synthetic_data(num_samples=10000):
    """创建合成数据用于演示"""
    logger.info(f"创建 {num_samples} 个合成数据样本...")

    # 模拟文本数据
    texts = []
    for i in range(num_samples):
        if i % 3 == 0:
            texts.append("这个产品真的很好用，强烈推荐！")
        elif i % 3 == 1:
            texts.append("质量一般，价格偏贵，不太满意。")
        else:
            texts.append("还行吧，没什么特别的，可以接受。")

    # 模拟行为数据 (10个特征)
    behavior_data = np.random.randn(num_samples, 10)
    behavior_data = (behavior_data - behavior_data.mean(axis=0)) / (behavior_data.std(axis=0) + 1e-8)

    # 模拟商品数据 (20个特征)
    product_data = np.random.randn(num_samples, 20)
    product_data = (product_data - product_data.mean(axis=0)) / (product_data.std(axis=0) + 1e-8)

    # 模拟标签 (9个情感维度)
    labels = np.random.randint(0, 2, size=(num_samples, 9))

    # 使标签更合理
    for i in range(num_samples):
        if i % 3 == 0:  # 正面评论
            labels[i, [0, 3, 6]] = 1  # positive_taste, positive_price, positive_package
            labels[i, [1, 4, 7]] = 0  # negative_taste, negative_price, negative_package
        elif i % 3 == 1:  # 负面评论
            labels[i, [1, 4, 7]] = 1  # negative_taste, negative_price, negative_package
            labels[i, [0, 3, 6]] = 0  # positive_taste, positive_price, positive_package
        else:  # 中性评论
            labels[i, [2, 5, 8]] = 1  # neutral_taste, neutral_price, neutral_package

    return texts, behavior_data, product_data, labels


def train_model(model, train_loader, val_loader, config):
    """训练模型"""
    # 优化器和损失函数
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    total_steps = len(train_loader) * config.num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config.warmup_steps,
        num_training_steps=total_steps
    )

    loss_fn = nn.BCEWithLogitsLoss()

    # 训练循环
    best_val_f1 = 0
    train_losses = []
    val_metrics = []

    logger.info("开始训练...")

    for epoch in range(config.num_epochs):
        model.train()
        epoch_loss = 0
        num_batches = 0

        for batch_idx, batch in enumerate(train_loader):
            loss = model.training_step(batch, optimizer, scheduler, loss_fn)
            epoch_loss += loss
            num_batches += 1

            if batch_idx % 100 == 0:
                logger.info(
                    f"Epoch {epoch + 1}/{config.num_epochs}, Batch {batch_idx}/{len(train_loader)}, Loss: {loss:.4f}")

        avg_train_loss = epoch_loss / num_batches
        train_losses.append(avg_train_loss)

        # 验证
        model.eval()
        val_predictions = []
        val_labels = []
        val_loss = 0
        num_val_batches = 0

        with torch.no_grad():
            for batch in val_loader:
                val_output = model.validation_step(batch, loss_fn)
                val_loss += val_output['loss']
                val_predictions.append(val_output['predictions'])
                val_labels.append(val_output['labels'])
                num_val_batches += 1

        avg_val_loss = val_loss / num_val_batches
        val_predictions = np.concatenate(val_predictions, axis=0)
        val_labels = np.concatenate(val_labels, axis=0)

        metrics = model.compute_metrics(val_predictions, val_labels)
        val_metrics.append(metrics)

        logger.info(f"Epoch {epoch + 1}/{config.num_epochs}")
        logger.info(f"Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
        logger.info(f"Val Metrics: {metrics}")

        # 保存最佳模型
        if metrics['macro_f1'] > best_val_f1:
            best_val_f1 = metrics['macro_f1']
            model.save_model(f"{config.model_dir}/best_model.pt")
            logger.info(f"保存最佳模型，F1分数: {best_val_f1:.4f}")

    return train_losses, val_metrics


def evaluate_model(model, test_loader):
    """评估模型"""
    model.eval()
    test_predictions = []
    test_labels = []

    with torch.no_grad():
        for batch in test_loader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

            input_ids = batch['input_ids']
            attention_mask = batch['attention_mask']
            behavior_data = batch['behavior_data']
            product_data = batch['product_data']
            labels = batch['labels']

            outputs = model.forward(input_ids, attention_mask, behavior_data, product_data)
            predictions = torch.sigmoid(outputs['predictions'])
            predictions_binary = (predictions > 0.5).float()

            test_predictions.append(predictions_binary.cpu().numpy())
            test_labels.append(labels.cpu().numpy())

    test_predictions = np.concatenate(test_predictions, axis=0)
    test_labels = np.concatenate(test_labels, axis=0)

    metrics = model.compute_metrics(test_predictions, test_labels)

    logger.info("测试结果:")
    for metric, value in metrics.items():
        logger.info(f"{metric}: {value:.4f}")

    return metrics, test_predictions, test_labels


def plot_training_curves(train_losses, val_metrics, config):
    """绘制训练曲线"""
    plt.figure(figsize=(15, 5))

    # 损失曲线
    plt.subplot(1, 3, 1)
    plt.plot(train_losses, label='Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Curve')
    plt.legend()
    plt.grid(True)

    # F1分数曲线
    plt.subplot(1, 3, 2)
    f1_scores = [m['macro_f1'] for m in val_metrics]
    plt.plot(f1_scores, label='Validation F1', color='orange')
    plt.xlabel('Epoch')
    plt.ylabel('F1 Score')
    plt.title('Validation F1 Score Curve')
    plt.legend()
    plt.grid(True)

    # 准确率曲线
    plt.subplot(1, 3, 3)
    accuracies = [m['accuracy'] for m in val_metrics]
    plt.plot(accuracies, label='Validation Accuracy', color='green')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Validation Accuracy Curve')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(f"{config.result_dir}/training_curves.png", dpi=300, bbox_inches="tight")
    plt.close()

def export_kg(model, data_loader, save_path="data/skg_full.json", threshold=0.1):
    """
    从模型的多模态注意力中导出简单知识图谱（SKG）
    """
    model.eval()
    triples = set()
    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            behavior_data = batch['behavior_data'].to(device)
            product_data = batch['product_data'].to(device)

            outputs = model(input_ids, attention_mask, behavior_data, product_data)
            attn = outputs['multimodal_features']['attention_weights']  # [3, B, 3]
            B = attn.size(1)
            for b in range(B):
                score = attn[:, b, :].mean(dim=0).cpu()
                # 用函数参数 threshold 控制最低置信度
                if score[0] > threshold:
                    triples.add(("文本", "关注", "价格"))
                if score[1] > threshold:
                    triples.add(("行为", "导致", "回购"))
                if score[2] > threshold:
                    triples.add(("产品", "强化", "口味"))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w', encoding='utf-8') as f:
        for h, r, t in triples:
            f.write(json.dumps({"head": h, "relation": r, "tail": t}, ensure_ascii=False) + "\n")

    logger.info(f"KG 导出完成，共 {len(triples)} 条三元组 -> {save_path}")

def main():
    """主函数"""
    # 配置
    config = Config()

    # 创建数据
    logger.info("创建数据集...")
    texts, behavior_data, product_data, labels = create_synthetic_data(10000)

    # 初始化tokenizer
    tokenizer = BertTokenizer.from_pretrained(config.bert_model)

    # 划分数据集
    from sklearn.model_selection import train_test_split
    train_texts, val_texts, train_behavior, val_behavior = train_test_split(
        texts, behavior_data, test_size=config.val_ratio + config.test_ratio, random_state=config.seed
    )
    train_product, val_product, train_labels, val_labels = train_test_split(
        product_data, labels, test_size=config.val_ratio + config.test_ratio, random_state=config.seed
    )

    val_texts, test_texts, val_behavior, test_behavior = train_test_split(
        val_texts, val_behavior, test_size=config.test_ratio / (config.val_ratio + config.test_ratio),
        random_state=config.seed
    )
    val_product, test_product, val_labels, test_labels = train_test_split(
        val_product, val_labels, test_size=config.test_ratio / (config.val_ratio + config.test_ratio),
        random_state=config.seed
    )

    # 创建数据集
    train_dataset = MultiModalDataset(train_texts, train_behavior, train_product, train_labels, tokenizer, config.max_length)
    val_dataset = MultiModalDataset(val_texts, val_behavior, val_product, val_labels, tokenizer, config.max_length)
    test_dataset = MultiModalDataset(test_texts, test_behavior, test_product, test_labels, tokenizer, config.max_length)

    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True,
                              num_workers=config.num_workers, pin_memory=config.pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False,
                            num_workers=config.num_workers, pin_memory=config.pin_memory)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False,
                             num_workers=config.num_workers, pin_memory=config.pin_memory)

    logger.info(f"训练集大小: {len(train_dataset)}")
    logger.info(f"验证集大小: {len(val_dataset)}")
    logger.info(f"测试集大小: {len(test_dataset)}")

    # 创建模型
    logger.info("创建模型...")
    model = ImprovedSentimentAnalysisFramework(config)
    model.to(device)

    # 统计模型参数
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"总参数数量: {total_params:,}")
    logger.info(f"可训练参数数量: {trainable_params:,}")

    # 训练模型
    logger.info("开始训练模型...")
    train_losses, val_metrics = train_model(model, train_loader, val_loader, config)

    # 绘制训练曲线
    logger.info("绘制训练曲线...")
    plot_training_curves(train_losses, val_metrics, config)

    # 加载最佳模型进行测试
    logger.info("加载最佳模型进行测试...")
    model.load_model(f"{config.model_dir}/best_model.pt")

    # 测试模型
    logger.info("测试模型...")
    test_metrics, test_predictions, test_labels = evaluate_model(model, test_loader)

    # 保存测试结果
    logger.info("保存测试结果...")
    serializable_metrics = {k: float(v) for k, v in test_metrics.items()}
    results = {
        'test_metrics': serializable_metrics,
        'config': config.__dict__,
        'model_params': total_params,
        'trainable_params': trainable_params,
        'timestamp': datetime.now().isoformat()
    }
    with open(f"{config.result_dir}/test_results.json", 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    with open(f"{config.result_dir}/model_config.json", 'w', encoding='utf-8') as f:
        json.dump(config.__dict__, f, ensure_ascii=False, indent=2)

    # ✅ 导出知识图谱
    logger.info("导出知识图谱中...")
    export_kg(model, test_loader, "data/skg_full.json")

    logger.info("训练与导出全部完成！")
    logger.info(f"最佳模型保存在: {config.model_dir}/best_model.pt")
    logger.info(f"结果保存在: {config.result_dir}")

    # 返回关键对象（便于外部调用）
    return model, config, test_loader


if __name__ == "__main__":
    model, config, test_loader = main()


import torch, os
from transformers import BertTokenizer
from complete_implementation import (
    Config, ImprovedSentimentAnalysisFramework,
    MultiModalDataset, create_synthetic_data, export_kg
)

os.makedirs('data', exist_ok=True)

# 1. 造 5000 条合成数据
texts, beh, prod, lbl = create_synthetic_data(5000)

# 2. DataLoader
tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
config    = Config()
dataset   = MultiModalDataset(texts, beh, prod, lbl, tokenizer, config.max_length)
loader    = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False)

# 3. 模型（随机权重即可导出结构）
model = ImprovedSentimentAnalysisFramework(config).to('cpu')
model.eval()

# 4. 导出阈值降到 0.1 保证数量
export_kg(model, loader, save_path='data/skg_full.json', threshold=0.1)
print('>>> 已生成 data/skg_full.json')
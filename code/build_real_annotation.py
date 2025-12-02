import os
import json
import torch
import pandas as pd
import numpy as np
from openpyxl import load_workbook
from openpyxl.worksheet.datavalidation import DataValidation
from transformers import BertTokenizer
from complete_implementation import (
    Config, MultiModalDataset, ImprovedSentimentAnalysisFramework,
    device, logger
)
from torch.utils.data import DataLoader

# ---------- 配置 ----------
BATCH_SIZE = 32
TOP_K      = 1200
FINAL_N    = 1000
MODEL_PATH = "models/best_model.pt"
JSON_IN    = "combined.json"
CSV_OUT    = "data/annot_triples_real.csv"
TEST_JSON  = "data/test_100.json"
os.makedirs("data", exist_ok=True)

# ---------- 1. 加载模型 ----------
config = Config()
tokenizer = BertTokenizer.from_pretrained(config.bert_model)
model = ImprovedSentimentAnalysisFramework(config).to(device)
model.load_model(MODEL_PATH)
model.eval()

# ---------- 2. 读取评论 ----------
with open(JSON_IN, 'r', encoding='utf-8-sig') as f:
    raw = json.load(f)
texts = [rec[k] for rec in raw for k in rec if k.strip('\ufeff\ufffe') == '评论内容'][:8000]

# ---------- 3. 真实特征 ----------
beh_df  = pd.read_csv('behavior.csv',  index_col='user_id')
prod_df = pd.read_csv('product.csv', index_col='sku_id')
rev_df  = pd.read_csv('review.csv')          # comment_id,user_id,sku_id,评论内容

# 按评论顺序对齐特征
behavior, product = [], []
for idx, rec in enumerate(raw[:len(texts)]):
    cid = rec.get('comment_id', f'C{idx:06d}')
    uid = rev_df.loc[rev_df['comment_id']==cid, 'user_id'].values
    sid = rev_df.loc[rev_df['comment_id']==cid, 'sku_id'].values
    if len(uid)==0 or len(sid)==0 or uid[0] not in beh_df.index or sid[0] not in prod_df.index:
        # 兜底随机向量
        behavior.append(np.random.randn(10).astype(np.float32))
        product.append(np.random.randn(20).astype(np.float32))
        continue
    uid, sid = uid[0], sid[0]
    behavior.append(beh_df.loc[uid].values.astype(np.float32))
    product.append(prod_df.loc[sid].values.astype(np.float32))

behavior = np.stack(behavior)
product  = np.stack(product)
# 标准化
behavior = (behavior - behavior.mean(0)) / (behavior.std(0) + 1e-8)
product  = (product  - product.mean(0))  / (product.std(0)  + 1e-8)
labels   = np.zeros((len(texts), 9), dtype=np.float32)

dataset = MultiModalDataset(texts, behavior, product, labels, tokenizer, config.max_length)
loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                     num_workers=0, pin_memory=False)

# ---------- 4. 抽取高置信三元组 ----------
triples = []
with torch.no_grad():
    for batch in loader:
        b_txt = [texts[i] for i in batch['index']] if 'index' in batch else None
        outs = model(batch['input_ids'].to(device),
                     batch['attention_mask'].to(device),
                     batch['behavior_data'].to(device),
                     batch['product_data'].to(device))
        attn = outs['multimodal_features']['attention_weights']  # [3,B,3]
        score = attn.mean(dim=0).cpu().numpy()
        for idx, sc in enumerate(score):
            global_idx = batch['index'][idx] if 'index' in batch else len(triples) + idx
            txt = b_txt[idx]  # ← 新增
            if sc[0] > 0.1:
                triples.append(("文本", "关注", "价格", float(sc[0]), txt))
            if sc[1] > 0.1:
                triples.append(("行为", "导致", "回购", float(sc[1]), txt))
            if sc[2] > 0.1:
                triples.append(("产品", "强化", "口味", float(sc[2]), txt))
        if len(triples) >= TOP_K:
            break

# 去重 + 排序
triples = list(set(triples))
triples.sort(key=lambda x: x[3], reverse=True)
triples = triples[:FINAL_N]

# ---------- 5. 生成双人标注 CSV ----------
df = pd.DataFrame(triples, columns=['head', 'relation', 'tail', 'confidence', 'text'])
df['label_A'] = ''
df['label_B'] = ''
df.to_csv(CSV_OUT, index=False)

# Excel 版带下拉菜单
excel_path = CSV_OUT.replace('.csv', '.xlsx')
df.to_excel(excel_path, index=False)
wb = load_workbook(excel_path)
ws = wb.active
dv = DataValidation(type="list", formula1='"0,1"', allow_blank=False)
dv.add(f"E2:F{len(df)+1}")
ws.add_data_validation(dv)
wb.save(excel_path)

logger.info(f"✅ 高置信三元组已导出 -> {excel_path}")

# ---------- 6. 生成 test_100.json ----------
test_records = []
for h, r, t, conf in triples[:100]:
    test_records.append({
        "head": h,
        "relation": r,
        "tail": t,
        "confidence": round(conf, 3),
        "label": None
    })
with open(TEST_JSON, 'w', encoding='utf-8') as f:
    json.dump(test_records, f, ensure_ascii=False, indent=2)

logger.info(f"✅ 测试集骨架 -> {TEST_JSON}")
logger.info("下一步：1. 双人标注 Excel；2. 回填 label；3. 运行 human_eval()")
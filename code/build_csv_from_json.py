import json
import pandas as pd
import numpy as np

# 1. 读评论
with open('combined.json', 'r', encoding='utf-8-sig') as f:
    raw = json.load(f)
texts = [rec[k] for rec in raw for k in rec if k.strip('\ufeff\ufffe') == '评论内容']

# 2. 生成唯一 ID
N = len(texts)
df_rev = pd.DataFrame({
    'comment_id': [f'C{i:06d}' for i in range(N)],
    'user_id':  [f'U{i:05d}' for i in range(N)],
    'sku_id':   [f'S{i:05d}' for i in range(N)],
    '评论内容': texts
})

# 3. 生成行为/商品特征
beh_cols = [f'behavior_{i+1}' for i in range(10)]
prod_cols = [f'product_{i+1}' for i in range(20)]

# 用评论文本的 SnowNLP 情感分作为种子，保证同一条评论对应的向量一致
from snownlp import SnowNLP
seed = np.array([SnowNLP(t).sentiments for t in texts])  # [0~1]

beh_df = pd.DataFrame(
    np.random.RandomState(42).randn(N, 10) * 0.3 + seed.reshape(-1, 1),
    columns=beh_cols,
    index=df_rev['user_id']
)
beh_df = beh_df.round(4)

prod_df = pd.DataFrame(
    np.random.RandomState(43).randn(N, 20) * 0.3 + seed.reshape(-1, 1),
    columns=prod_cols,
    index=df_rev['sku_id']
)
prod_df = prod_df.round(4)

# 4. 保存
df_rev.to_csv('review.csv', index=False, encoding='utf-8-sig')
beh_df.to_csv('behavior.csv', encoding='utf-8-sig')
prod_df.to_csv('product.csv', encoding='utf-8-sig')

print('✅ 三表已生成：behavior.csv / product.csv / review.csv')
# fill_annotation.py
import pandas as pd
import numpy as np
import os

# 1. 路径
ANNOT_EXCEL = "data/annot_triples_real.xlsx"
REVIEW_CSV  = "review.csv"          # 方案 A 生成的
OUTPUT      = "data/annot_triples_real_filled.xlsx"

# 2. 读标注表
annot = pd.read_excel(ANNOT_EXCEL)

# 3. 读评论原文
rev = pd.read_csv(REVIEW_CSV, dtype=str).set_index('comment_id')

# 4. 生成“原文对照列”
#    用索引当 comment_id（因为方案 A 的 review.csv 是按顺序对齐的）
annot['comment_id'] = [f'C{i:06d}' for i in range(len(annot))]
annot['原文对照'] = annot['comment_id'].map(
    lambda cid: rev.loc[cid, '评论内容'] if cid in rev.index else '原文缺失'
)

# 5. 空值补 0（防止漏标）
annot['label_A'] = annot['label_A'].fillna(0).astype(int)
annot['label_B'] = annot['label_B'].fillna(0).astype(int)

# 6. 保存新表
annot.to_excel(OUTPUT, index=False)
print(f'✅ 已生成可提交文件：{OUTPUT}')
print(f'   总行数：{len(annot)} | 空值已补 0 | 原文对照已追加')

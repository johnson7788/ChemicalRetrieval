# 困难负样本与任务标签规则

实现：`src/chemretrieval/hard_negatives.py`；种子集训练划分结果：`data/sample/hard_negatives_train.jsonl`、`reports/hard_negatives_train.json`。

## 结构关系分类（按判定顺序）

1. `stereoisomer`：非立体 canonical SMILES 相同、立体 canonical SMILES 不同（手性/几何异构）。
2. `constitutional_isomer`：分子式相同但连接方式不同。
3. `same_scaffold_different_substituent`：Bemis-Murcko 骨架相同但结构不同。
4. `high_similarity_different_scaffold`：骨架不同但 Morgan/Tanimoto 达到阈值（默认 0.4）。
5. `image_confusable_proxy_only`：仅缩略图像素相似度达到阈值（默认 0.8）。

## 任务核对（防止相关性误标为负样本）

- **exact_match**：任何不同 canonical SMILES 的实体都可是负样本；异构体、手性差异、同骨架不同取代基是高难候选。
- **similarity_scaffold**：按基准协议，同 Bemis-Murcko 骨架就是相关项，**绝不能**作为负样本；仅不同骨架但高 Tanimoto 的候选可作为负样本。输出中的 `negative_for` 字段已按此过滤。
- 子结构、反应和图片/文本对齐任务另有自己的标签规则，不直接复用 pairwise 负样本。
- `image_similarity` 是 32×32 灰度缩略图的余弦代理，只用于挑出待核验候选；**不是** OCSR/视觉模型的错误率结论。正式实验需用实际图片检索误检和 OCSR 结果替换或复核该代理。

## 输出字段

`query_id`、`candidate_id`、`tanimoto`、`relationship`、`same_scaffold`、`same_formula`、`same_connectivity`、`image_similarity`、`negative_for`、`categories`。

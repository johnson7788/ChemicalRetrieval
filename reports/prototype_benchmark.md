# chemretrieval-prototype-v1 benchmark

生成时间：2026-12-24T02:14:34Z

本报告评测确定性 Morgan 指纹基线，不代表已训练的统一神经模型。

## 数据与基线

- 候选库：28 个 PubChem 种子实体；scaffold 数 7
- 指纹：Morgan radius=2，n_bits=2048，chirality=True
- 索引构建耗时：4.703 ms

## 结果

| 任务 | 查询数 | 指标 | 数值 |
| --- | ---: | --- | ---: |
| 精确匹配 | 56 | top1_accuracy | 1.0000 |
| 精确匹配 | 56 | mrr | 1.0000 |
| 相似检索（同骨架相关性） | 24 | recall@1 | 0.1493 |
| 相似检索（同骨架相关性） | 24 | recall@5 | 0.5685 |
| 相似检索（同骨架相关性） | 24 | recall@10 | 0.7262 |
| 相似检索 | 24 | mrr | 0.9635 |

无相关项的查询已跳过：4 个。

| 子结构（RDKit 图匹配） | 6 | set_match_rate | 1.0000 |
| 非法输入处理 | 10 | pass_rate | 1.0000 |

## 失败案例（相似检索 recall@10 最低）

- Ibuprofen, (+-)-（pubchem:CID3672）：relevant=14，recall@10=0.214
- Aspirin（pubchem:CID2244）：relevant=14，recall@10=0.500
- Methyl Salicylate（pubchem:CID4133）：relevant=14，recall@10=0.500
- Norepinephrine（pubchem:CID439260）：relevant=14，recall@10=0.500
- Epinephrine（pubchem:CID5816）：relevant=14，recall@10=0.500

## 固定协议

- 候选库：data/sample 的全部 28 个实体；检索任务不学习参数。
- 精确匹配：每个实体 1 条 canonical SMILES + 1 条随机非 canonical SMILES，共 56 条查询。
- 相似检索：排除自身；相关性定义为同一 Bemis-Murcko 骨架，不用指纹阈值倒推标签。
- 子结构：6 条固定 SMARTS，期望集合由独立 RDKit 图匹配计算。
- 非法输入：空串、非法 SMILES/SMARTS 等须返回错误且不返回结果。

## 未完成

图像/文本对齐、GNN 训练、反应检索、困难负样本重排、统一模型与消融实验尚未评估。

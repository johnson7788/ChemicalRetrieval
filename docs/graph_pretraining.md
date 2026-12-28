# 分子图编码器与掩码预训练（第 3–4 周）

实现：`src/chemretrieval/encoders/graph.py`、`src/chemretrieval/training/pretrain.py`；
训练脚本：`scripts/pretrain_graph.py`。

## 图编码器

- 每个原子：27 维特征（degree、formal charge、aromaticity、H 数、hybridization、
  chirality、in-ring、radical electrons），原子类型使用 12 类 embedding
  （10 种元素 + unknown + mask）。
- 每个键：2 个有向边共享键类型 embedding 与 9 维键特征（共轭、成环、立体化学）。
- 2 层 GINE 风格消息传递（hidden 64），残差 + LayerNorm；输出
  **原子级嵌入** `atom_embeddings [N_atoms, 64]` 与
  **分子级嵌入** `mol_embedding [B, 64]`（mean + max readout，L2 归一化）。
- 同时输出原子类型/键类型预测头，供掩码预训练使用。
- 可选分支：SMILES 字符 2–4 gram hashing（256 维）经线性投影加到图向量；
  3D 用 RDKit ETKDGv3（固定 seed）生成坐标，经线性投影加到原子嵌入。
  本种子集 28 个分子全部成功生成 3D 坐标。

## 预训练目标

训练仅使用 `entity_split.train` 的 22 个图（60 epoch，batch 22，lr 1e-3，AdamW）。
每个 epoch：

1. 随机遮蔽约 15% 原子（atom_type 置换为 mask token、特征清零、3D 坐标清零），
   训练原子类型交叉熵；
2. 随机遮蔽约 15% 键（双向边类型屏蔽、特征清零），训练键类型交叉熵；
3. 同一 batch 做两次 dropout 前向，得到两个图视图，施加对称 InfoNCE
   （temperature 0.2，loss 权重 0.5）。

损失 = 原子重建 + 键重建 + 0.5 × 对比损失。
checkpoint 包含 `model_config`、`pretrain_config`、`state_dict`、逐 epoch
`history` 与 `n_graphs`。

## SMILES / 3D 特征消融

四个变体同 seed=42、同架构宽度、同训练轮数，仅输入特征分支不同。
评估协议与 `benchmarks/prototype_v1.json` 相同：全部 28 实体中排除自身，
相似检索的相关项为同 Bemis-Murcko 骨架（24 个有相关项的查询）。

| 变体 | 参数量 | 最终训练 loss | 原子掩码准确率 | 键掩码准确率 | Recall@1 | Recall@5 | Recall@10 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| graph | 42,514 | 1.133 | 0.789 | 0.865 | 0.146 | 0.458 | 0.565 | 0.946 |
| graph+smiles | 58,962 | 1.012 | 0.763 | 0.865 | 0.142 | 0.392 | 0.556 | 0.979 |
| graph+3d | 42,770 | 1.112 | 0.816 | 0.838 | 0.072 | 0.333 | 0.519 | 0.696 |
| graph+smiles+3d | 59,218 | 1.042 | 0.763 | 0.865 | 0.133 | 0.378 | 0.609 | 0.910 |
| Morgan/Tanimoto 基线（前序） | — | — | — | — | 0.149 | 0.568 | 0.726 | 0.964 |

**结论与限制**：单 seed、仅 28 个种子实体，所有 GNN 变体在本协议的 Recall@10 都低于
指纹基线；+SMILES 与 +3D 没有带来稳定收益，+3D 单独还明显降低 MRR，只有
“+SMILES+3D”比 graph-only 的 Recall@10 略高。该结果只说明管线已跑通、可以比较，
**不能**断定大规模数据上的趋势。3D 坐标只用固定 ETKDGv3 构象，未做构象集成。

产物：

- `artifacts/graph_pretrain/graph.pt`、`graph_smiles.pt`、`graph_3d.pt`、
  `graph_smiles_3d.pt`
- 对应 `*_history.json`（配置 + 逐 epoch loss/准确率）
- `reports/graph_pretrain_ablation.json`：完整结果与说明

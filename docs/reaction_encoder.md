# 反应编码器与分子–反应记录匹配（第 7–8 周）

实现：`src/chemretrieval/reaction_data.py`、`src/chemretrieval/encoders/reaction.py`、
`src/chemretrieval/training/reaction_matching.py`；脚本：`scripts/build_ord_reaction_seed.py`、
`scripts/train_reaction_matching.py`；报告：`reports/reaction_matching.{json,md}`。

## 数据

真实数据来自 Open Reaction Database 的 HuggingFace 分片
`data/00/ord_dataset-00005539a1e04c809a9a78647bea649c.parquet`（CC BY-SA 4.0）。
固定 SHA-256 与来源写入 `data/reactions/ord_seed/manifest.json`。

- 750 条可用反应：单目标产物、2 个反应物（可能多于 1 个 canonical 组分）；
- 454 个唯一产物、528 个唯一反应物、974 个唯一分子图；
- 条件覆盖：温度 750、溶剂 741、催化剂 750、试剂 750（收率作为测量值另存，不作为查询条件）；
- 按产物 canonical SMILES 分组切分：train 613 反应/364 产物、val 59/45、test 78/45；
  同一产物不跨 split，避免产物泄漏；
- 训练每产物取一条最高收率的代表反应（确定性 tie-break），避免同产物其他反应被 InfoNCE
  错当负例；val/test 使用该 split 的全部反应。

## 模型

- **ReactionContextEncoder**：两个反应物的图向量（来自共享 MolecularGraphEncoder）均值池化，
  与温度/溶剂/催化剂/试剂的 512 维 hashing 文本特征分别投影、拼接、融合 MLP，输出
  64 维 L2 归一化反应上下文向量。**产物不作为查询输入**。
- 产物侧：同一图编码器 → `product_proj` → 64 维归一化向量。
- 联合训练：图编码器 + 反应上下文编码器 + product_proj；对称 InfoNCE
  （temperature 0.07）+ 0.5 × 对角匹配 BCE。
- 200 epoch；364 条训练代表反应；参数量 133,874；checkpoint：
  `artifacts/reaction_matching/reaction_matcher.pt`（含 graph/reaction/train 配置与 history）。

## 结果（完整产物候选库 454 个）

| 方向 | split | 查询数 | R@1 | R@5 | R@10 | MRR |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 反应物+条件 → 产物 | val | 59 | 0.831 | 0.949 | 1.000 | 0.889 |
| 反应物+条件 → 产物 | test | 78 | 0.705 | 0.974 | 0.974 | 0.823 |
| 产物 → 反应记录（750 条上下文） | val | 45 产物 | 0.778 | 1.000 | — | 0.862 |
| 产物 → 反应记录 | test | 45 产物 | 0.733 | 0.911 | — | 0.820 |

随机选一个产物的 Top-1 chance = 1/454 = 0.0022。**注意**：这是小分片上的基于产物的候选检索，
不是反应收率预测或逆合成；单一产物/最高收率代表策略也只适用于本原型。

典型误检（Top-1）：一对只相差 F 在芳环间/对位位置的近类似产物互相混淆
（test 真实目标排名第 2）。完整 30 条误检样例在 `reports/reaction_matching.json`
的 `reaction_context_to_product.test.top1_errors`。

## 复现

```bash
.venv/bin/python scripts/build_ord_reaction_seed.py --out data/reactions/ord_seed
.venv/bin/python scripts/train_reaction_matching.py --epochs 200
.venv/bin/python -m pytest -q
```

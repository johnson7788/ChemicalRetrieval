# 固定候选池重排：v2 协议隔离（P0 修复）

> 2026-12-24 GPT 复核发现 v1 重排训练候选池包含验证/测试实体（三个 test 实体都曾作为
> 候选负例/正例参与训练），因此 v1 只能作 query-level 留出，不能作新分子或新骨架留出。
> **v1 结果已废弃，本文件只采用 v2。** 旧产物见 `reports/reranker_comparison.{json,md}`，
> 仅作审计历史保留。

实现：`src/chemretrieval/training/reranker.py`、`scripts/train_reranker_v2.py`；
报告：`reports/reranker_comparison_v2.{json,md}`；权重：`artifacts/reranker_v2/`。

## 三种留出协议

| 协议 | 训练查询 | 训练候选池 | 评估候选池 | 可用于声明 |
| --- | --- | --- | --- | --- |
| query_level_leave_out | entity_split.train 的 eligible 查询 | 全部 28 实体，排除查询自身 | 全部 28，排除自身 | 仅查询级留出（不能声称新实体泛化） |
| entity_level_holdout | 同上 | **仅 entity_split.train 实体** | 全部 28，排除自身 | 新实体留出（训练未见 val/test 实体） |
| scaffold_level_holdout | scaffold_split.train 的 eligible 查询 | **仅 scaffold_split.train 实体** | 全部 28，排除自身 | 未见骨架（本题 4 个 xanthine 骨架不在 train） |

- 每个查询的候选池是固定的 Morgan/Tanimoto Top-K：entity/query 用 K=20，scaffold train 只有
  19 个实体所以 K=18。候选池正例覆盖率记录在 v2 JSON。
- 相关性规则与原型基准相同：同一 Bemis-Murcko 骨架即相关（多正例）。
- entity-level 的候选池只由 train 实体构成，val/test 实体完全不进入训练查询/候选/标签；
  scaffold-level 的训练候选只用 scaffold_train，模型特征也使用在 scaffold_train 上训练的
  `artifacts/scaffold_holdout` 图/对齐模型，避免使用已见过 xanthine 的 entity-split 模型特征。
- 特征：fingerprint Tanimoto、graph cosine、alignment structure cosine、结构属性 cosine、
  MW 差、XLogP 差；只在训练对上拟合 z-score。Triplet（全部正负对，margin 0.1）与
  Listwise（多正例 ListNet softmax）各训练 3 个 seed × 300 epoch。
- 每个协议有对应 checkpoint（如 `artifacts/reranker_v2/entity_level_holdout_triplet.pt`）。

## 结果（test，seed 均值）

| 协议 | test 查询 | before Top-1 | before R@5 | triplet Top-1 | triplet R@5 | listwise Top-1 | listwise R@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| query_level_leave_out | 3 | 1.000 | 0.563 | 1.000 | 0.462 | 0.889 | 0.554 |
| entity_level_holdout | 3 | 1.000 | 0.563 | 0.667 | 0.341 | 0.667 | 0.443 |
| scaffold_level_holdout | 4 | 1.000 | 1.000 | 0.333 | 0.583 | 0.000 | 0.000 |

**结论**：协议隔离后，两种学习重排器都没有带来提升：entity-level Top-1 1.0→0.667，
scaffold-level Top-1 1.0→0.333（Triplet）/ 0（Listwise）；旧 `query_level` 数字只能用于
查询级留出。由于 test 只有 3–4 条查询，这只是描述性结果，不足以做显著性结论。

v1 的混淆类型分组同样基于 query-level 候选池，不能作为 entity/scaffold 留出的证据；
本 v2 不再引用该表。完整 val/test 指标与每 seed 明细见 `reports/reranker_comparison_v2.json`。

## 复现

```bash
.venv/bin/python scripts/train_reranker_v2.py --epochs 300
.venv/bin/python -m pytest -q
```

# 冻结模型评测（第 11–12 周）

脚本：`scripts/train_scaffold_holdout.py`、`scripts/evaluate_frozen.py`；
报告：`reports/frozen_eval.{json,md}`。

## 两个留出设定

- **entity_test**：`entity_split.test`（Toluene、Aspirin、L-Leucine；3 个），
  用 entity-split 训练的 `whole_molecule_only` 模型评测；这些骨架在 entity train 出现过。
- **unseen_scaffold_test**：`scaffold_split.test` 的 4 个 xanthine
  （Theophylline、Caffeine、Paraxanthine、Theobromine）。为真正未见骨架，
  用 `scaffold_split.train` 19 个实体**从随机初始化**重训图编码器（60 epoch）
  + 整分子对齐（500 epoch），保存于 `artifacts/scaffold_holdout/`.
  其 scaffold 不在 scaffold train 中出现，已由报告 `scaffold_context` 验证。

## 冻结保证

- 全部 `eval()` + `no_grad`，无优化器、无参数更新；
- 评测前后对 8 个数据/权重文件取 SHA-256 并比对，`hash_check.all_unchanged=true`；
- 每个 checkpoint、split、report 和配置的散列/路径在 JSON 报告里；
- 不对 test 做超参选择（epochs 固定 60/500，seed=42）。

## 对比对象

- **指纹基线**：Morgan/Tanimoto structure→structure 同骨架检索；
- **独立模态 / 专用基线**：graph-only GNN structure→structure；
  DECIMER OCSR image→structure（SMILES 预测 → Morgan 检索）；
- **统一模型**：whole_molecule_only 的 structure→image、image→structure、
  structure→description、description→structure、structure→name、name→structure
  六方向，以及 structure→structure。

## 关键结果

| 设定 | 指纹 R@10 | graph-only R@10 | 统一 structure→image R@1 | 统一 image→structure R@1 | OCSR image→structure Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| entity_test (3) | 0.714 | 0.488 | 0.667 | 0.333 | 1.000 |
| unseen_scaffold_test (4) | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 |

（R@10 是结构→结构同骨架 Recall@10；OCSR Top-1 是指纹检索后的正确率，见 JSON 的 `ocsr_specialist_image_to_structure`。）

**观察**：留出的 3 个 entity test 上统一模型仍可做部分结构→图片匹配；但面对完全
未见的 xanthine 骨架，所有六个跨模态方向 R@1 都变成 0，而专用 OCSR 仍为 1.0。
这是统一模型小样本泛化失败的直接证据，也是“特殊场景保留专用方法”的主要依据。

完整六方向逐指标、JSON 哈希与误检在 [reports/frozen_eval.md](../reports/frozen_eval.md)。

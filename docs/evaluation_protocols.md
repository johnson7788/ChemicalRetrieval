# 三种留出评测口径（P0 修复）

GPT 复核指出 v1 重排把测试实体当作训练候选。为避免把所有实验都混成同一种“test”，
从 v2 起固定以下三个口径；引用指标时必须写明用的是哪种。

## 定义

| 口径 | 训练查询 | 训练候选池 | 评测查询 | 能声明什么 |
| --- | --- | --- | --- | --- |
| **查询级留出 query-level** | entity_split.train | 可包含全部 28 实体的候选（旧 v1 做法） | entity_split.test | 仅查询级泛化；不能声称新分子或新骨架 |
| **实体级留出 entity-level** | entity_split.train | **仅 entity_split.train 实体** | entity_split.test 3 个实体 | 未见实体 id 的留出；测试实体不参与训练或作为训练候选 |
| **骨架级留出 scaffold-level** | scaffold_split.train 19 实体 | **仅 scaffold_split.train 实体** | scaffold_split.test 4 个 xanthine | 未见骨架；测试骨架不在训练中 |

所有口径的评测 gallery 都是 28 实体（去除查询自身）；相似检索标签为同 Bemis-Murcko 骨架。
`entity_test` 的 3 个查询骨架其实在 entity train 中出现过，因此它**不是**未见骨架评测。
骨架级必须使用 `artifacts/scaffold_holdout/` 的模型（从 scaffold_split.train 从随机初始化
重训；特征也来自对应数据 split），不能使用见过 xanthine 的 entity-split 特征模型。

## 评测覆盖与结果索引

- **查询级**：仅 v2 重排的 `query_level_leave_out` 协议；见
  `docs/reranker.md`。该协议 test Top-1 1.0、R@5 0.563；**不能拿来声明新分子泛化**。
- **实体级**：v2 重排 `entity_level_holdout`（Triplet/Listwise Top-1 均 0.667，低于
  fingerprint baseline 1.0）；统一模型在 `entity_test` 的六方向结果见
  `docs/frozen_eval.md`（structure→image R@1 0.667）。
- **骨架级**：统一模型在 `unseen_scaffold_test` 六方向 R@1 全 0、OCSR 1.0；v2 重排
  `scaffold_level_holdout` Triplet Top-1 0.333 / Listwise 0 / baseline 1.0。
  见 `docs/frozen_eval.md`、`reports/reranker_comparison_v2.md`。

## 判定规则（从 P0 起）

1. 报告任何“test”数字必须标注三种口径之一；不再使用不带口径的“all-24 提升”作为泛化证据。
2. 仅 entity-level 与 scaffold-level 可用于“新分子/未见骨架”声明。
3. 重排候选池在训练阶段若包含 val/test 实体，结果只能归类为 query-level，必须明确标注。
4. 3–5 条查询的差异仅作描述性结果，不做显著性结论。

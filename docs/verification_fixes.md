# GPT 复核 P0 修复记录（2026-12-24）

依据：[todo_v2.md](./todo_v2.md) · 旧清单 [todo.md](./todo.md) 的 21/21 已标为历史，
不再作为验收结论。

## P0 修复与验证

| # | 问题 | 修复 | 验证 |
| ---: | --- | --- | --- |
| 1 | 多任务头初始化时 seed 未生效 | `scripts/train_multitask.py` 在创建 graph encoder / task heads 之前 `seed_everything(args.seed)`；`scripts/train_reaction_matching.py` 的 seed 也移到数据/模型入口前；审计其余训练入口（`pretrain_graph.py`、`train_multimodal.py`、`train_ablation.py`、`train_scaffold_holdout.py`、`train_scorer`）均先设 seed 后初始化。 | `tests/test_reproducibility.py` 从零子进程重训两次，checkpoint 所有张量 `torch.equal`，report 的 config/results/before/history 字段完全一致。 |
| 2 | 训练前基线评测未关 Dropout | `train_multitask.py` 的 baseline `with torch.no_grad()` 中显式 `model.eval()`；`evaluate_alignment_gallery` 也显式 `model.eval()`；其余 eval 函数确认在 eval 模式下（`embed_graphs`、`evaluate_alignment`、`evaluate_multitask`、`reaction_metrics`、`load_*_checkpoint`）。 | baseline all-24 Recall@10 从旧的 0.544643（Dropout 开启）修正为 **0.565476**；训练后仍 0.821429，绝对提升 **25.60pp**（旧报告 27.68pp 是错误基线）。 |
| 3 | 相同 seed 重训不一致 | 同 #1 的固定顺序；新增 `tests/test_reproducibility.py`。 | `pytest` 通过；两个新进程同 seed 训练 2 epoch，权重逐张量相等，指标/损失一致。 |
| 4 | 重排训练候选池包含 val/test 实体 | v1 废弃；新增 `scripts/train_reranker_v2.py`（原 `scripts/train_reranker.py` 改为转调 v2）。`entity_level_holdout` 训练候选只用 `entity_split.train`；`scaffold_level_holdout` 训练候选与图/对齐特征都只用 `scaffold_split.train` 的模型。 | entity-level Top-1：baseline 1.0 → Triplet 0.667 / Listwise 0.667；scaffold-level 1.0 → 0.333 / 0。旧的 `query_level_leave_out` 保留但只标为查询级留出。 |
| 5 | 缺少三种留出口径 | `docs/evaluation_protocols.md` 定义 query-level / entity-level / scaffold-level 的训练候选池、评估候选池和可声明范围。 | reranker 的 `reports/reranker_comparison_v2.json` 有 3 协议 × 2 loss × 3 seed；统一模型见 `reports/frozen_eval.json`（entity test + unseen scaffold）。 |
| 6 | 受影响权重/指标/SHA 需重算 | 多任务重训 → `artifacts/multitask/multitask.pt` 覆盖更新；v2 重排权重 → `artifacts/reranker_v2/*.pt`；用 `scripts/build_artifact_manifest.py` 重算 `reports/artifact_hashes.json`（34 文件，21 checkpoint）。 | 旧 leaky reranker 权重已删除；旧 v1 报告加 DEPRECATED 标；manifest 更新；`artifacts/scaffold_holdout` 等冻结权重仍由 `frozen_eval` 的 hash check 保护。 |
| 7 | 最终报告基线/可复现性描述不准确 | 更新 `FINAL_REPORT.md`、`README.md`、`docs/multitask_knowledge.md` 使用修复后的数值与口径；旧数值显式标为 superseded。 | 修改后的数值来自重训 report：baseline R@10 0.565、after 0.821；multitask test F1 1.0、knowledge test R@5 0.333/R@1 0。 |

## 重训后的当前多任务数值

- 训练前图编码器 all-24 相似检索 R@10：**0.565476**（旧 .544643 作废）
- 训练后 all-24 R@10：**0.821429**（old after unchanged）
- test 局部结构功能团 F1：**1.0**（旧 .952 作废）
- 知识检索 all-28：R@1 .750 / R@5 .857；held-out val R@1 0；test R@1 0 / R@5 .333（旧 .667 作废）

## 尚未完成的 P0/后续

- P0 修复后的结果仍只有 3–4 条查询、一个未见骨架；不构成统计显著性的泛化证据。
- GPT 提出的 P1 单一 checkpoint 统一模型已完成（见 `docs/unified_model.md`）；
  P1 数据扩展数据层已完成（`docs/scale_expansion.md`），100k 规模训练及 100k 文献/活性/专利关联仍未做，见 `todo_v2.md`。
- 旧 `todo.md` 的 21/21 只是历史勾选，不代表 V2 验收；V2 完成度按 `todo_v2.md` 计。

# V4 评测协议补充（2026-12-26）

原预注册协议保持原样：[v4_evaluation_protocol_v1_frozen_20261225.md](v4_evaluation_protocol_v1_frozen_20261225.md)
（sha256 `a9200567bb0d6a5915effdbacbcee2e3f2a58ad5d09cad6c0da842bb399e0048`）；机器配置快照在
`reports/v4_evaluation_protocol_v1_frozen_20261225.json`（`bcd35d6bf756921587e51754226719f85190d3bf0df51bcd08e317291234b00c`）。
本补充**仅替换六方向主指标的方向集合**，不改变 seeds、候选库、保护门槛与 test 政策。

## 主方向（替代 v1 中的 raw description 方向）

1. structure_to_image
2. image_to_structure
3. structure_to_name
4. name_to_structure
5. structure_to_description_deid
6. description_deid_to_structure

原始模板 description 两个方向只作 **ablation**，不进入主 macro。原因是 R1 明确要求主分析
使用去标识描述，且 deid 有 2,370 个 multi-positive query（17,514 条正例边，最大 34），
不能继续用 one-positive 的严格排序口径。六个主方向使用同一批 10,000 条 V4 val 查询
（query_ids sha256 `00ee17f913e2e12d0afa0ada3f1a4caf81356c67e93883bd077bb06222a52089`），候选库 all-100k。

同骨架 guard 单独使用 `structure_to_structure_scaffold`：`list(positives.keys())` 的
**7,791** 个 valid query，排除自身，不使用全 10,000 的分母。

## 指标定义（两者分列）

- **多正例 Hit@1**：top-1 候选中至少有一个属于 positives，布尔值后按 query 平均。
- **集合 Recall@1**：`|top1 ∩ positives| / |positives|`，按 query 平均；与 Hit@1 不相等，
  多正例 query 会有较小值。Hit@5/10 与 set Recall@5/10 使用相同 top-k，两者分列。
- 主排序：score 降序，同分按 `entity_id` 升序（`rank_candidates`）。
- **并列敏感性**：`tie_any_hit` = 只要与最高分并列的任一候选为正确即算 hit，仅另表报告，
  不作为主指标。
- 缺六方向任一 direction 时 **禁止计算 macro**（`required_macro` 直接失败）。

## 覆盖表与检查

- 逐方向覆盖：`reports/v4_r1_coverage_table.json`（表见 [v4_r1_coverage_table.md](v4_r1_coverage_table.md)）。
  六个主方向 val n_valid=10,000、coverage=1.0；guard n_valid=7,791。
- 构造样例检查：`reports/v4_r1_contract_checks.json` 覆盖并列排序、tie-any 敏感性、
  候选顺序不变性、正例遗漏检出、重复文本多正例（Hit@1=1 但 set Recall@1=.5）、
  缺方向禁止宏平均；全部通过。
- 协议文件：`reports/v4_r1_protocol_delta.json`（含 v1 与新 protocol 文件 hash）。
- 本步骤**不训练任何模型**。

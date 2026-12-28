# 100k 结构检索协议审计（2026-12-25）

审计脚本：`scripts/audit_scale_graph_protocol.py`；
原始结果：`reports/scale_graph_protocol_audit.json`、`reports/scale_gine_near_duplicate_robustness.json`。

## 1. 查询、候选库与切分

- 全体 100,000 条结构作为候选库，查询自身从候选中排除；相关性=同 Bemis-Murcko scaffold。
- eligible = 全 100k 中存在至少 1 个同 scaffold 的其他实体：entity-level 8,754 / 10,000，
  scaffold-level 7,944 / 9,322。
- GINE 与 Morgan 使用**完全相同的 eligible 查询**：query-id SHA-16 分别为
  `694bf7789e386851`（entity）、`9ab26a5662cdf26e`（scaffold）；两报告 eligible 数一致。
- 三个 seed 使用相同 split、候选库与查询；Morgan 是确定性基线（同一值用于三 seed）。
- split id 哈希（SHA-256 前 12）：
  entity train `9d0648df4f12` / val `ab9399ab8a6a` / test `a8aaf14c35c4`；
  scaffold train `efb783065f71` / val `bc71093185ec` / test `18ff4e539040`。

## 2. 数据隔离审计

- 100,000 entity_id / InChIKey / canonical SMILES 全唯一；无含 `.` 的多组分 SMILES
  （构建时已过滤 multi_component 18,971 条）。
- **entity-level** 是随机实体切分，**不保证 scaffold 隔离**：train-test 共享 2,003 个 scaffold；
  1,022 个 InChIKey 连通性块跨 split。它的结果不能当未见骨架泛化，仅作为 entity-level。
- **scaffold-level** train/test 的 scaffold 交集 0；但发现 **6 个 InChIKey 连通性块跨 split**，
  均为质子化/电荷态差异（InChIKey 后缀 `-O` 对 `-N`，如 CID3954/CID3955），不是立体异构。
  这是小幅近重复泄漏，需要披露。
- scaffold test → scaffold train 的 Morgan top-1 Tanimoto：median 0.541、p90 0.762、max 1.0；
  375/9,322（4.0%）≥0.9、714（7.7%）≥0.8、1,616（17.3%）≥0.7。scaffold 隔离不等于无近邻。
- **scaffold val 退化**：16,101 个实体全属 `c1ccccc1` 一个 scaffold，不能作为广泛选型
  validation；模型选型主要用 entity val（8,770 eligible）并在最终报告里单独说明。

## 3. 逐查询配对差：20ep 掩码 GINE − Morgan（test）

每 query 的 hit@1 差（GINE − Morgan），相同 eligible 查询，bootstrap 1000 次（seed 20261224）：

- entity-level 三 seed 平均差：−0.1203 / −0.1078 / −0.1075；CI 并集 −0.1308 … −0.0979。
- scaffold-level：−0.1790 / −0.1561 / −0.1577；CI 并集 −0.1905 … −0.1451。
- 完整 hit@5 / hit@10 / MRR@10 配对差和 CI 见 JSON。

**审计结论**：对比在查询集合/候选库/相关性上公平，负结果成立；但必须披露上述
near-duplicate 与 scaffold val 退化。后续监督 GINE 的 test 评估在这份审计之后按冻结配置执行。

## 4. 近重复剔除后的稳健性（对监督 GINE）

`reports/scale_gine_near_duplicate_robustness.json`：

| scaffold test 子集 | n | Morgan Hit@1 | GINE+SupCon Hit@1 |
| --- | ---: | ---: | ---: |
| all eligible | 7,944 | .725 | .885 |
| max-train Tanimoto < .9 | 7,659 | .748 | .910 |
| < .8 | 7,407 | .766 | .919 |
| < .7 | 6,664 | .792 | .925 |

排除近重复后监督 GINE 的增益仍然存在（Delta .13–.16）。

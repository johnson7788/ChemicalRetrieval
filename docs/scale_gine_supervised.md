# 100k 监督对比 GINE：从负结果到超过 Morgan（2026-12-25）

脚本：`scripts/train_scale_gine_supervised.py`、`scripts/evaluate_scale_gine_super.py`、
`scripts/analyze_scale_gine_errors.py`、`scripts/evaluate_scale_gine_controls.py`、
`scripts/audit_near_duplicate_robustness.py`。
报告：`reports/scale_gine_super_*.json`、`reports/scale_gine_super_test.json`、
`reports/scale_gine_controls.json`、`reports/scale_gine_error_analysis.json`。

## 1. 动机与冻结配置

20ep masked GINE 在 test 低于 Morgan（.685/.561 vs .797/.725 Hit@1），
按 GPT 建议先审计协议（见 `docs/scale_graph_protocol_audit.md`），再做有监督对比。

- **SupCon**：same-scaffold 正例，group-balanced 采样（anchor 256 + positive 256 =512 图/step），
  lr=3e-4，temperature=0.1，5 epoch；只在对应 split 的 train 上训练。
- 初始化：20ep masked GINE checkpoint（`artifacts/scale_graph/{scope}_seed{seed}.pt`）；
  另做 random-init 对照。
- 配置在 validation 上选定后冻结（`reports/scale_gine_super_gate.json`），**test 仅评一次**。

## 2. Validation 证据（选型用）

| 方法 | entity val Hit@1 | scaffold val Hit@1 |
| --- | ---: | ---: |
| Morgan | .8019 | .8831 |
| GINE 20ep 预训练 | .6862 | .9137 |
| random-init SupCon | .9052 | .9850 |
| **GINE+SupCon 3 seeds 均值** | **.9228** | **.9866** |

scaffold val 全是 `c1ccccc1`（16,101 条），不是多样 validation；因此结论主要依靠
entity val 选型 + 最终 scaffold test。配置和门槛在看到监督 GINE 的 test 前已冻结。

## 3. Test 结果（frozen config，3 seeds）

| scope | method | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| entity-level | Morgan | .7972 | .9321 | .9533 | .8560 |
| entity-level | GINE+SupCon | **.9295 ± .0004** | .9751 | .9842 | .9495 |
| scaffold-level | Morgan | .7250 | .9153 | .9456 | .8059 |
| scaffold-level | GINE+SupCon | **.8849 ± .0031** | .9695 | .9802 | .9213 |

Paired per-query Hit@1 difference（GINE − Morgan，3 seeds 逐 query 平均）：

- entity-level **+0.1323**, 95% CI [+.1245, +.1397]
- scaffold-level **+0.1600**, 95% CI [+.1519, +.1681]
- 三个 seed 单独的 scaffold Hit@1 ∈ [.8808, .8882]，均高于 Morgan .7250；
  **gate pass**（主指标 scaffold Hit@1 过线、3 seed 一致、paired CI 排除 0）。

## 4. 控制对照：提升来自哪里

| 变体 | entity test Hit@1 | scaffold test Hit@1 |
| --- | ---: | ---: |
| Morgan 指纹 | .7972 | .7250 |
| untrained GINE (seed42) | .6999 | .5948 |
| GINE 20ep masked pre-training | .6854 | .5607 |
| random-init SupCon (seed42) | .9108 | .8539 |
| **GINE pretrain + SupCon** | **.9295** | **.8849** |

- 仅 mask 预训练不赢 Morgan（甚至略低于未训练 GINE）——之前负结果成立。
- same-scaffold SupCon 是主要收益来源（从随机 init 也已经 .911/.854）。
- 预训练 init 在 SupCon 之后仍给 ~+1.9pp (entity) / +3.1pp (scaffold)，说明表示初值有用，
  但不能把全部增益归于预训练。

## 5. 误差分析与稳健性

- 逐 query win/loss：entity GINE-only 1,307 vs Morgan-only 96；
  scaffold 1,498 vs 155。
- 分组（entity / scaffold delta Hit@1）：小 scaffold 组提升最大
  (2–5 组：.553→.800 / .556→.781)，大组提升较小（>1000 组：.933→.996 / .778→.988）；
  MW 各段均正；含 stereo marker 的查询也正（+0.103 / +0.139），但略低于非 stereo；
  acyclic scaffold 上的提升只有 +.008（Morgan 已 .992）。
- 失败样例仍存在（e.g. perfluoro oxane、steroid、多取代大环）；
  all 3 seeds 都 miss but Morgan hit 的仍有：entity 96 / scaffold 155。
- 近重复剔除后 scaffold 增益仍 .13–.16（见 protocol audit 第 4 节）。
- 这个“超过”只在 **same-scaffold retrieval** 这个定义下成立；不是通用化学相似度、
  活性或逆合成结论。scaffold-level 仍留 6 个 charge-state 近重复。

### 5.1 换个相关性定义：Tanimoto 阈值

`scripts/evaluate_scale_gine_tanimoto_relevance.py` →
`reports/scale_gine_tanimoto_relevance.json`。相关 = query-candidate Tanimoto ≥ 阈值
（top-10 hit，seed 均值）。

| scope | threshold | Morgan Hit@1 | GINE+SupCon Hit@1 |
| --- | ---: | ---: | ---: |
| entity | .5 | .922 | .687 |
| entity | .7 | .508 | .316 |
| entity | .8 | .258 | .173 |
| scaffold | .5 | .921 | .695 |
| scaffold | .7 | .502 | .315 |
| scaffold | .8 | .254 | .156 |

Morgan 的 top1 平均 Tanimoto 是 .705/.702，GINE+SupCon 只有 .595/.594。
**换成 Tanimoto-threshold 相关性后 Morgan 明显更强**。因此不能声称 GINE 是通用相似度模型；
它的收益来自 same-scaffold 监督目标，对指纹近邻的定义并没有赢。

后续尝试（MSE 蒸馏、score fusion、threshold InfoNCE，均只在 validation）也没有补上
Tanimoto 阈值缺口，见 [scale_gine_tanimoto_attempts.md](scale_gine_tanimoto_attempts.md)。

## 6. 决策

GPT 的预先门槛（scaffold-level Hit@1 过 Morgan、3 seed 稳定、paired CI >0）**通过**。
因此 100k 多模态联合训练在**该门槛**上允许继续，但本轮尚未启动。注意门槛是在
same-scaffold 相关性上过的；Tanimoto-threshold 上 GINE 并未超过 Morgan。

# 让 GINE 追上 Tanimoto 阈值相关性：三组改进尝试（2026-12-25）

前置：GINE+SupCon 在 same-scaffold 上超过 Morgan，但在 Tanimoto≥.7 上仍低
（entity val：GINE .3284 vs Morgan .5111；test .316 vs .508）。本轮只在 **entity validation**
上试改进，未调用 test（保持冻结）。

## 尝试 1：余弦 → Morgan Tanimoto 的 MSE 蒸馏

从 GINE+SupCon 模型继续：`loss = SupCon + w · MSE(cos, Tanimoto)`（random batch512）。

| 配置 | val same-scaffold Hit@1 | val Tanimoto≥.7 Hit@1 |
| --- | ---: | ---: |
| GINE+SupCon(base) | .9222 | .3284 |
| w=.5, 1ep | .9249 | .3287 |
| w=5, 1ep | .9231 | .3306 |
| w=20, 3ep | .9230 | .3317 |

蒸馏 loss 从 .052 降到 .019，但阈值 hit1 只 +.003，远没到 .511。
**结论：全局 MSE 蒸馏几乎无效，same-scaffold 基本保持。**

脚本：`scripts/train_scale_gine_distill.py`；报告：
`reports/scale_gine_distill_entity_seed42_w0.5_e1.json`、`...w5_e1.json`、`...w20_e3.json`；
checkpoint `artifacts/scale_gine_distill/`。

## 尝试 2：GINE 余弦 + Morgan Tanimoto 的 score-level fusion

`sim = α·GINE_cosine + (1−α)·Morgan_Tanimoto` 在 entity val 的 α 网格（Δ：same-scaffold hit1 / Tani≥.7 hit1）：

| α | same Hit@1 | Tani≥.7 Hit@1 |
| ---: | ---: | ---: |
| .0 (Morgan) | .8019 | .5111 |
| .05 | .8208 | .5106 |
| .10 | .8363 | .5080 |
| .25 | .8676 | .5008 |
| .50 | .8927 | .4921 |
| .75 | .9089 | .4778 |
| 1.0 (GINE+SupCon) | .9222 | .3284 |

same-scaffold 单调升、Tanimoto threshold 单调降，没有 α 同时超过 Morgan 两者。
**简单加权融合不行**。`reports/scale_gine_morgan_fusion_val.json`。

## 尝试 3：Tanimoto≥.7 作为多正例标签的 threshold InfoNCE

从 GINE+SupCon 出发，随机 batch512 的 Tanimoto≥.7 对为多正例做 InfoNCE（scale10, lr1e-4, 1ep）：

- val same-scaffold Hit@1 **.8528**（下降），Tani≥.7 Hit@1 **.3239**（没有提高）
- 平均 512 行中只有 **9.1 行**（1.8%）有阈值正例 → 训练信号极稀疏。

脚本 `scripts/train_scale_gine_threshold.py`；报告
`reports/scale_gine_threshold_entity_seed42_e1.json`。

## 4. Neighbor-aware hard-positive InfoNCE（修正随机 batch 正例稀疏）

先预计算 entity train 80k 的 Morgan top-10 邻居（`scripts/build_scale_tanimoto_neighbors.py`，
`reports/scale_gine_train_neighbors_stats.json`）：34,775/80k anchor 有 top1≥.7，
top10 中 103,466 对≥.7。训练时每步抽 256 anchor、各配一个≥.7 邻居，用 batch 内
Tanimoto≥.7 全对做多正例 InfoNCE，并加 small SupCon 正则。

| 累计训练 | val same-scaffold Hit@1 | val Tanimoto≥.7 Hit@1 |
| --- | ---: | ---: |
| GINE+SupCon 起点 | .9222 | .3284 |
| 1ep（sup w=.5）* | .8822 | .3448 |
| 再2ep（sup w=.1） | .8288 | .3613 |
| 再1ep（纯 threshold，sup w=0） | .8136 | .3710 |

*第一轮只有日志值（随后 report 的 Path 序列化报错，checkpoint 存在）。阈值相关性确实升到 .371，
但仍远低于 Morgan .511；same-scaffold 掉到 .814，接近 Morgan .802。**还不足以两全**。
脚本 `scripts/train_scale_gine_hardpos.py`，报告 `reports/scale_gine_hardpos_entity_seed42_*.json`。

## 5. 局部子结构监督：预测 2048 位 Morgan 指纹

在 GINE 上加 2048 位指纹预测头（BCE；GINE+SupCon init），2 epoch：

- val same-scaffold Hit@1 .9277（略升），Tanimoto≥.7 Hit@1 .3292（几乎没变）。
- 预测 bit 的 accuracy .986（基频造成）、F1 仅 .248；把预测 bit 二值化后做 Tanimoto 检索，
  ≥.7 命中率是 0。**局部 bit 监督没有把图嵌入变成 Tanimoto 空间。**

`scripts/train_scale_gine_bitpred.py`、
`reports/scale_gine_bitpred_entity_seed42_e2.json`、`reports/scale_gine_bitpred_eval.json`。

## 6. RRF / 排名融合：一个 bug 的更正

- 修好两个 bug 前曾出现 .920/.516 的“RRF 超两基线”，但后来 test 反常暴露：
  ① `argpartition` 取 top20 后没有按 sim 排序 → rank 是任意顺序；
  ② 对 RRF 的 `gs/ts` 忘记把 query 自身设为 -1（top1 是 self）。
- 现在 `self=-1` + top20 正确排序后，weighted RRF（`w_g/(60+rank_g)+1/(60+rank_t)`, k=60,
  GINE top20 ∪ Morgan top20）validation：w=0 → same .8024/tani .5111；
  w=.1 → .8759/.4761；w=.5 → .8992/.4409；w=1 → .9111/.4170；w=1.5 → .9210/.4005。
  **没有任何权重同时超过 Morgan**。旧 RRF gate/test 数字已删除并撤回。
- 更正后的记录：`reports/scale_gine_morgan_rrf_weights_val.json`。

## 7. 阈值约束型 rerank（目前唯一同时保住两边的实用混合方案）

规则：在 GINE top20 ∪ Morgan top20 候选中，取 Tanimoto≥.7 的候选并按 GINE 余弦选最高分；
若没有≥.7 候选，则用 GINE top1（该 query 本来就没有阈值正例）。这样**不会丢掉 Morgan 的
Tanimoto 阈值命中**，只用 GINE 在阈值候选里改善 same-scaffold。

| 集 | method | same-scaffold Hit@1 | Tanimoto≥.7 Hit@1 |
| --- | --- | ---: | ---: |
| entity val | Morgan | .8025 | .5111 |
| entity val | GINE+SupCon | .9222 | .3284 |
| entity val | threshold-constrained | **.8921** | **.5111** |
| entity test | Morgan | .7971 | .5078 |
| entity test | GINE+SupCon | .9293 | .3184 |
| entity test | threshold-constrained | **.8991** | **.5078** |

test paired same-scaffold diff vs Morgan = +.0950，95% CI [+.0950, +.1092]；
Tanimoto 差 = 0（按构造持平）。配置先冻结在 `reports/scale_gine_threshold_constrained_gate.json`，
test 后才看结果。`scripts/evaluate_gine_threshold_constrained_rerank.py`。

**结论**：仍没有单一 GINE 表征在 Tanimoto 阈值上超过 Morgan；但阈值约束的 GINE rerank
在保持 Morgan 阈值结果不变的同时，把 same-scaffold Hit@1 从 .797 提到 .899。
这是 hybrid（使用 Morgan 候选/阈值），不是纯 GINE 胜利；若要纯 GINE 需要更深的
neighbor-aware ranking 目标或 fingerprint-augmented 编码器。

## 8. 学习式 pairwise reranker（Morgan top10 候选）

`scripts/train_scale_gine_pairwise_reranker.py`；entity train 80 万候选对，
特征 = [GINE cosine, Morgan Tanimoto, Morgan 候选 rank]；三类 logistic 标签：
same-scaffold / Tanimoto≥.7 / union。val 上用同一 top10 候选池比较：

| 重排目标 | val same-scaffold Hit@1 | val Tanimoto≥.7 Hit@1 |
| --- | ---: | ---: |
| 原 Morgan top1 | .8019 | .5111 |
| same-scaffold logistic | .9029 | .2335 |
| Tanimoto logistic | .8019 | .5111 |
| union logistic | .8948 | .4805 |

`reports/scale_gine_pairwise_reranker_val.json`。same 目标可以把 same 提到 .903，
但牺牲 Tani；Tani 目标基本退化成 Morgan；union 两个都未过。**学习式 reranker 也没有两全**。

# ChemRetrieval-FM 原型最终报告

生成日期：2026-12-24（2026-12-25 增补 100k 监督对比 GINE 结果） · 137 项测试通过

> ⚠️ **v1 的 todo 21/21（100%）验收结论已被 GPT 独立复核指出过于乐观**（训练可复现性、
> 重排数据隔离、模型统一性）。本修订版完成了 P0 实验可信度修复，旧 v1 检查清单只保留为历史；
> V2 进度见 [todo_v2.md](../docs/todo_v2.md)（**16/16**：P0 7/7 已修复；单一 checkpoint 统一模型 4/4；
> P1 数据扩展 5/5：100k 实体、100k 描述/属性知识卡、70,916 反应、2,008 未见骨架；
> 10,000 张 rich 知识卡接入 6,758 BioAssay / 4,971 PubMed / 285 专利标识）。
> P0 逐项修复记录见 [docs/verification_fixes.md](../docs/verification_fixes.md)。

这是从空仓库搭建的多模态化学检索研究原型。结论先说：
**精确/子结构检索与 OCSR 专用模型有效；共享表征只在一些留出检索方向上有小样本信号，
不能证明统一基础模型已优于专用方法。** 所有实验都很小（实体查询 3 个、未见骨架查询 4 个），
下文数字是流程验收，不是可发表的泛化结论。

## 1. 数据版本

| 数据产物 | 版本 / 获取时间 | 规模与切分 | 来源 / 许可 |
| --- | --- | --- | --- |
| PubChem 多模态种子 | `chemretrieval-pubchem-seed`；2026-12-24T02:02:45Z | 28 实体，140 条模态记录；structure/name/image/description 覆盖 100%，实体切分 22/3/3，骨架切分 19/5/4 | PubChem PUG-REST/PUG-View；逐条来源见 `data/sample/modalities.jsonl` |
| ORD 反应种子 | `ord-reaction-seed-v1`；SHA-256 `5326c1f7…16b53a` | 750 反应、454 唯一产物、528 唯一反应物；按产物分组 train/val/test = 613/59/78 反应（364/45/45 产物） | ORD HuggingFace shard；CC-BY-SA-4.0 |
| PubChem 知识卡 | `chemretrieval-knowledge-seed-v1`；2026-12-24T05:41:35Z | 28 实体，均有性质和文献，28 条有 BioAssay summary，13 个有 PUG-View 专利标识；专利不是完整计数 | PUG-REST assaysummary + PUG-View Literature/Patents |
| OCSR 预测 | DECIMER 2.8.1；2026-12-24T03:30:13Z | 28 张 300×300 结构图 | `data/sample/ocsr_decimer_predictions.json` |
| 固定基准协议 | v1；seed=42 | 56 精确查询、24 同骨架相似查询、6 子结构 SMARTS、10 非法输入 | `benchmarks/prototype_v1.json` |

完整数据字典：`docs/data_dictionary.md`。所有数据集登记在 `data/sample/manifest.json` /
`data/reactions/ord_seed/manifest.json`。

## 2. 模型权重与冻结哈希

27 个 checkpoint（以及 40 个数据/权重文件）的完整 SHA-256 在
[reports/artifact_hashes.json ](artifact_hashes.json)。主要权重：

| 模型 | checkpoint | SHA-256 前缀 |
| --- | --- | --- |
| 图预训练（4 变体） | `artifacts/graph_pretrain/{graph,graph_smiles,graph_3d,graph_smiles_3d}.pt` | f11c4773 / 3067844b / 8abd44f6 / c5f00d7c |
| 整分子对齐（基线） | `artifacts/alignment/whole_molecule_only.pt` | c6791e10 |
| 结构约束对齐 | `artifacts/alignment/with_structural_constraints.pt` | 18f67bc5 |
| 反应匹配 | `artifacts/reaction_matching/reaction_matcher.pt` | 6814ceed |
| 重排 v2（3 协议 × 2 loss） | `artifacts/reranker_v2/{query_level_leave_out,entity_level_holdout,scaffold_level_holdout}_{triplet,listwise}.pt` | 见 hash 清单 |
| 多任务知识模型（重训） | `artifacts/multitask/multitask.pt` | 6636cb11 |
| 未见骨架重训 | `artifacts/scaffold_holdout/{graph,alignment}.pt` | 4eb994f9 / 4e8507b2 |
| 5 变体消融 | `artifacts/ablation/*.pt` | 见 hash 清单 |
| P1 统一模型 ChemRetrievalFM | `artifacts/chemretrieval_fm/{entity_level,scaffold_level}_seed{42,43,44}.pt` | 见 hash 清单 |

冻结评测 `reports/frozen_eval.json` 确认：评测前后 8 个数据/权重文件的 SHA-256 一致，
`hash_check.all_unchanged=true`，全部 eval/no_grad。

## 3. 关键结果

### 3.1 确定性基线与索引

- 精确匹配（56 条查询，含随机非 canonical SMILES）：Top-1 = 1.000。
- Morgan/Tanimoto 同骨架相似检索（24 查询）：Recall@1/@5/@10 = 0.149 / 0.568 / 0.726，MRR 0.964。
- 子结构（6 条 SMARTS）：集合完全一致率 1.000；非法输入回归 10/10。
- FAISS 语义索引：4 个模态 gallery 的 96 维向量，FAISS 与 NumPy Top-5 一致；
  28 条诊断查询六个方向 R@1 = 0.643–0.750，平均查询延迟约 0.004ms。

来源：`reports/prototype_benchmark.md`、`reports/semantic_index_eval.md`。

### 3.2 图预训练 / 跨模态对齐 / OCSR

- 图预训练 60 epoch 同骨架 Recall@10：graph 0.565、+SMILES 0.556、+3D 0.519、
  +SMILES+3D 0.609，均低于指纹基线 0.726；**SMILES/3D 没有稳定收益**。
- 整分子对齐（500 epoch，entity test，28 候选库）：structure→image
  R@1/@5/@10 = 0.667 / 1.0 / 1.0；structure→description = 0 / 0.667 / 1.0；
  structure→name = 0 / 0.667 / 0.667。结构约束版未带来提升。
- DECIMER/OCSR 专用对照（28 图）：SMILES 有效率 1.0、canonical 精确匹配 0.321、
  Morgan 检索 Top-1 0.929/Top-5 1.0；同 entity test 子集 Top-1 1.0，未见骨架 4 个也 1.0。

来源：`docs/graph_pretraining.md`、`reports/multimodal_alignment.md`、`reports/ocsr_baseline.md`。

### 3.3 反应 / 重排 / 多任务 / 冻结评测 / 消融

| 任务 | 结果（小样本） | 报告 |
| --- | --- | --- |
| ORD 反应匹配 | test 反应物+条件→产物 R@1 0.705 / R@5 0.974 / MRR 0.823；产物→反应记录 R@1 0.733 | `docs/reaction_encoder.md` |
| Triplet vs Listwise 重排 v2 | entity-level Top-1 1.0→0.667（Triplet/Listwise 相同）；scaffold-level 1.0→0.333/0；query-level 旧协议已标 DEPRECATED（仅查询留出） | `docs/reranker.md` |
| 多任务联合训练（重训） | all-24 相似检索 R@10 0.565→0.821；test 功能团 F1 1.0；知识卡 held-out test R@5 0.333/R@1 0 | `docs/multitask_knowledge.md` |
| 冻结 entity test (3) | 统一 structure→image R@1 0.667；OCSR image→structure R@1 1.0 | `docs/frozen_eval.md` |
| 冻结未见骨架 (4) | 统一六个跨模态方向 R@1 全 0；OCSR image→structure 1.0 | `docs/frozen_eval.md` |
| 逐项消融（500 epoch） | full test 宏 R@1 0；去掉 shared/local/reaction/hard 后分别为 0 / 0.056 / 0 / 0.111，差异≤0.111（3 查询） | `docs/ablation.md` |

### 3.4 P1 单一 checkpoint 统一模型 ChemRetrievalFM

- 一个 282,731 参数的 `ChemRetrievalFM` checkpoint 同时包含共享 96 维结构/图像/文本 trunk、
  25 维局部属性头与反应上下文编码器；一个训练器联合五类损失（跨模态、相似、局部属性、
  知识关联、反应匹配），不是多个独立模型拼接。
- 2 协议（entity-level / scaffold-level）× 3 seeds × 300 epoch；逐任务、逐 seed 指标见
  `reports/chemretrieval_fm.json`；仅加载 checkpoint 的独立评测
  （`scripts/evaluate_chemretrieval_fm.py`）与训练时 seed42 的 eval 逐字段一致。
- **entity-level test 均值**：跨模态宏 R@1 0.037、相似 R@10 0.770、功能团 F1 0.931、
  knowledge R@5 0.778 / R@1 0、reaction R@1 0.585。
  **scaffold-level** 跨模态 R@1 全 0、功能团 F1 0、reaction R@1 0.457。
- 与先前专用/单任务模型比较：跨模态宏 R@1 .278→.037、reaction .705→.585、多任务相似
  .810→.770，部分下降；知识 R@5 .333→.778 略升。**工程统一达成，但未证明统一训练获益。**
  详见 [docs/unified_model.md](../docs/unified_model.md)。

## 4. 失败案例与不可信结论

- **未见骨架泛化崩塌**：模型在 scaffold_split.train 训练后，对 4 个 xanthine 的
  六方向跨模态 R@1 全为 0；OCSR 专用模型仍为 1.0。共享表征没有跨骨架泛化证据。
- **OCSR 不是完美的精确器**：它只有 0.321 canonical 精确匹配，错误包括 Phenol 的
  `[O]` 自由基预测被最近邻指到 Benzoic Acid、Aniline 的 `[NH]` 预测被指到 Toluene。
- **反应混例**：test Top-1 错误有只差芳环氟位置的类似产物混淆（真值排第 2）。
- **重排没有收益（v2 协议隔离后）**：entity-level Top-1 1.0→0.667；
  scaffold-level Top-1 1.0→0.333/0。v1 的候选池含 val/test 实体，已废弃；
  旧“普通样本”分组结论不再作为 entity/scaffold 留出证据。
- **知识关联不泛化**：all-28 知识卡 R@1 0.750 主要来自训练卡；val/test R@1 都是 0。
- **消融无统计结论**：3 个 test 查询，一个样本翻转 = 宏平均 R@1 ±0.167；
  full 没有超过早先 whole-molecule-only（test 宏 R@1 0.278）。
- **全流程限制**：所有结果均为极小种子集（3 个 val、3 个 test、4 个未见骨架）上的
  smoke-level 指标；没有多 seed 置信区间，也没有大库规模、全量 ORD/USPTO。
- **统一模型未带来稳定收益**：单 checkpoint 能完成五类任务，但 entity-level 跨模态宏 R@1
  0.037 低于 whole-only 0.278，反应 R@1 .585 低于专用 .705；scaffold-level 跨模态仍全 0。

### 3.5 P1 数据扩展（100k/50k）

- `data/pubchem_100k`：100,000 实体，structure/name/image/description 各 100,000（全覆盖）；
  image 为 160×160 RDKit 2D；description 是真实 SDF 属性的模板文字；knowledge=100,000
  property-only 卡 + 10,000 rich 卡（6,758 有 assay、4,971 有 PubMed、285 有专利标识）。
  entity test 10,000；scaffold test
  9,322 实体 / 2,008 未见骨架；1000-resample bootstrap 95% CI + seeds 42/43/44 protocol 已固定。
- `data/reactions/ord_50k`：70,916 条 ORD 反应，产物分组 60,167/6,285/4,464；
  28 种子中 6 个实体按 canonical SMILES 链接 234 条 reaction 模态（coverage 0→.2143）。
- 额外 100k Morgan/Tanimoto 基线（全 100k gallery，bootstrap 95% CI）：
  entity-level Hit@1 .797 [.789,.806]、Hit@10 .953、MRR@10 .856；
  scaffold-level Hit@1 .725 [.716,.734]、Hit@10 .946、MRR@10 .806。
  见 [reports/scale_fingerprint_baseline.md ](scale_fingerprint_baseline.md)。
- 额外 100k GINE 掩码预训练（20 epoch × 3 seeds，每 scope 仅其 train）：entity-level
  Hit@1 .685±.006、Hit@10 .816；scaffold .561±.010、Hit@10 .756，**均低于指纹基线**。
  见 [docs/scale_graph_pretraining.md](../docs/scale_graph_pretraining.md)。
- 后续 same-scaffold **监督对比 GINE**（5 epoch from pretrain ×3 seeds，先审计协议、冻结
  validation gate 后只评一次 test）：entity-level Hit@1 **.9295 vs Morgan .7972**；
  scaffold-level **.8849 vs .7250**；paired Hit@1 差 +.132/+.160，95% CI 不含 0，gate pass。
  但换 Tanimoto≥.7 相关性时 Morgan .508 vs GINE .316：收益限于 same-scaffold 定义。
  见 [docs/scale_gine_supervised.md](../docs/scale_gine_supervised.md)。
- 后续多种改进（MSE 蒸馏、score fusion、threshold InfoNCE、neighbor-aware hardpos、
  bit prediction）仍未能让纯 GINE 的 Tanimoto 阈值超过 Morgan；**阈值约束 hybrid rerank**
  在 test 上把 same-scaffold .797→.8991，同时保持 Morgan Tanimoto≥.7 .5078 不变。
  见 [docs/scale_gine_tanimoto_attempts.md](../docs/scale_gine_tanimoto_attempts.md)。
- **未做**：100k 规模统一 ChemRetrievalFM 全任务训练尚未开始；rich 10k 的 PubMed 来自 BioAssay 列（非 PUG-View
  Literature 全量），另外 90k 仅 property-only；100k 描述不是文献原文。
 详见 [docs/scale_expansion.md](../docs/scale_expansion.md)。

## 5. 哪些应该保留专用方法 / 哪些得到有限支持

**必须保留专用方法（有直接证据）**

- 精确分子匹配：RDKit 标准化 → canonical SMILES 哈希核验；
- 子结构匹配：RDKit 图匹配（向量相似度不能替代）；
- 图片→结构：DECIMER OCSR 在留出测试和未见骨架上均保持 1.0 Top-1；
- 结构相似：Morgan/Tanimoto 基线（R@10 0.726）仍优于预训练 GNN（0.565）。

**统一共享表征的有限正面信号**

- 多任务联合训练把 all-24 图编码器相似检索 R@10 从 0.565 提升到 0.821；
  （all-24 包含训练查询；公平的 entity-level reranker v2 上没有提升，不能当作泛化证据）
- entity test 上统一模型 structure→image R@1 0.667；FAISS 语义检索链路可用。

**不应声称的结论**

- 共享主干、局部约束、反应辅助、困难负例中任一组件带来稳定提升（消融不显著）；
- 知识关联已可泛化；未见骨架跨模态已可用；统一模型已达到基础模型水平。

**下一步**：扩大实体/反应/知识数据、采用更多 seed 和真正的验证集模型选择，
在 scaffold-disjoint 设置上重做所有比较，再决定是否投入统一基础模型。

## 6. 复现步骤

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev,index,train,reaction]"

# 数据与基线
.venv/bin/python scripts/build_pubchem_sample.py --names data/sample/pubchem_names.txt --out data/sample
.venv/bin/python scripts/make_splits.py
.venv/bin/python scripts/mine_hard_negatives.py
.venv/bin/python -m chemretrieval.cli benchmark

# 图编码器/预训练与对齐
.venv/bin/python scripts/pretrain_graph.py --epochs 60
.venv/bin/python scripts/train_multimodal.py --epochs 500

# 专用 OCSR 对照（独立环境，模型约 285MB）
PYSTOW_HOME="$PWD/.ocsr_cache" .venv-ocsr/bin/python scripts/run_decimer_ocsr.py
.venv/bin/python scripts/evaluate_ocsr_baseline.py

# 反应、语义索引、重排
.venv/bin/python scripts/build_ord_reaction_seed.py --out data/reactions/ord_seed
.venv/bin/python scripts/train_reaction_matching.py --epochs 200
.venv/bin/python scripts/evaluate_semantic_index.py
.venv/bin/python scripts/train_reranker_v2.py --epochs 300

# 知识多任务与最终评测/消融
.venv/bin/python scripts/fetch_pubchem_knowledge.py
.venv/bin/python scripts/train_multitask.py --epochs 300
.venv/bin/python scripts/train_scaffold_holdout.py
.venv/bin/python scripts/evaluate_frozen.py
.venv/bin/python scripts/train_ablation.py --epochs 500

# P1 单一 checkpoint 统一模型（entity/scaffold × 3 seeds）及 checkpoint-only 评测
.venv/bin/python scripts/train_chemretrieval_fm.py --epochs 300
.venv/bin/python scripts/evaluate_chemretrieval_fm.py \
  --checkpoint artifacts/chemretrieval_fm/entity_level_seed42.pt

# 测试
.venv/bin/python -m pytest -q
```

超参、epoch、seed 与产物路径在各阶段报告中固定并记录于 checkpoint；
`reports/artifact_hashes.json` 提供完整 SHA-256 清单。

## 7. 交付物索引

- [todo_v2.md](../docs/todo_v2.md) · [docs/verification_fixes.md](../docs/verification_fixes.md) ·
  [docs/evaluation_protocols.md](../docs/evaluation_protocols.md) ·
  [docs/unified_model.md](../docs/unified_model.md) ·
  [docs/scale_expansion.md](../docs/scale_expansion.md) · [README.md](../README.md) ·
  [docs/data_dictionary.md](../docs/data_dictionary.md)
- 报告：[prototype_benchmark ](prototype_benchmark.md)、
  [graph_pretrain_ablation ](graph_pretrain_ablation.json)、
  [multimodal_alignment ](multimodal_alignment.md)、
  [ocsr_baseline ](ocsr_baseline.md)、[reaction_matching ](reaction_matching.md)、
  [semantic_index_eval ](semantic_index_eval.md)、
  [reranker_comparison_v2 ](reranker_comparison_v2.md)、
  [multitask_knowledge ](multitask_knowledge.md)、
  [frozen_eval ](frozen_eval.md)、[ablation ](ablation.md)
  · [chemretrieval_fm ](chemretrieval_fm.md)

# ChemRetrieval-FM 原型

> **v0.1 开源发布（2026-12-28）**：[模型权重](https://www.modelscope.cn/models/InfoxmedModel/ChemicalRetrieval-FM) · [数据集](https://www.modelscope.cn/datasets/InfoxmedModel/ChemicalRetrieval-Data) · [GitHub 代码](https://github.com/johnson7788/ChemicalRetrieval)
>
> 模型是多个专用模型与工具（GINE+SupCon、B3、C1、RDKit、DECIMER）。统一模型 ChemRetrievalFM 仅为实验原型，未通过 V4/V5 验收，暂不开放。数据和模型权重不随 GitHub 代码仓分发。

**当前交付计划：[主线 A · 可选模型的化学检索系统](todo.md)**。首版聚焦分子结构检索、图像识别与查库、反应检索。以下为研究原型与历史实验记录。

按 [docs/todo.md](./docs/todo.md) 的 12 周计划，在空仓库上搭建的化学多模态检索原型。
**v1 的 21/21（100%）验收已被 GPT 独立复核指出过于乐观**，后续修复以
[docs/todo_v2.md](docs/todo_v2.md) 为准：**V2 清单 16 / 16（100%）**，其中 P0 7/7 已修复并验证，
单一 checkpoint 统一模型（ChemRetrievalFM）4/4 已实现并评测；P1 数据扩展 5/5 已完成
（含 10,000 张补了 BioAssay/PubMed/专利关联的 rich 知识卡）。
完整修正结果与失败案例见 [reports/FINAL_REPORT.md](reports/FINAL_REPORT.md) 与
[docs/verification_fixes.md](docs/verification_fixes.md)。

2026-12-25 后续诊断见 [docs/todo_v3.md](docs/todo_v3.md)（**5 / 6**）；100k 多模态阶段的目标与剩余项见 [todo_v4.md](todo_v4.md)。

same-scaffold 监督对比 GINE
在 100k 冻结 test 上超过 Morgan（entity Hit@1 .9295 vs .7972；scaffold .8849 vs .7250）；
Tanimoto≥.7 相关性上仍输 Morgan。见 [docs/scale_gine_supervised.md](docs/scale_gine_supervised.md)。

## v1 历史进度（旧勾选；v2 另见 todo_v2.md）

| 阶段 | 状态 | 说明 |
| --- | --- | --- |
| 第 1–2 周：多模态数据集 | 4 / 4 项完成 | 28 个 PubChem 种子实体；RDKit 标准化；覆盖率；实体/骨架划分 |
| 第 3–4 周：结构编码器 | 3 / 3 项完成 | Morgan/Tanimoto 基线、GINE 图编码器、原子/键掩码+对比预训练与 SMILES/3D 消融 |
| 第 5–6 周：跨模态对齐 | 3 / 3 | 视觉/文本编码器+适配器+共享主干、InfoNCE/匹配损失、结构约束、DECIMER OCSR 对照 |
| 第 7–8 周：多任务检索 | 4 / 4 | 统一响应、ORD 反应编码器/匹配、FAISS 语义索引、多任务知识关联完成 |
| 第 9–10 周：困难样本与排序 | 3 / 3 | 困难负样本、Triplet/Listwise 对比、混淆类型分组与普通样本回归完成 |
| 第 11–12 周：评测与消融 | 4 / 4 | 冻结对比/未见骨架、逐项消融、回归与最终汇总完成 |

逐项证据与阶段记录见 [docs/todo.md](./docs/todo.md)（历史）与 [docs/todo_v2.md](./docs/todo_v2.md)（当前）。

## 快速开始

已在 Python 3.12 + macOS arm64 验证。RDKit、FAISS、PyTorch 均为可选/声明依赖。

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev,index,train,reaction]"

# 数据、覆盖率、划分与泄漏检查
.venv/bin/python -m chemretrieval.cli stats --data data/sample --include-splits
cat data/sample/splits.json

# 三种检索问题保持独立：exact / substructure / similarity
.venv/bin/python -m chemretrieval.cli search --mode exact \
  --query "CC(=O)Oc1ccccc1C(=O)O" --top-k 5
.venv/bin/python -m chemretrieval.cli search --mode substructure \
  --query "c1ccccc1" --top-k 5 --no-vectors
.venv/bin/python -m chemretrieval.cli search --mode similarity \
  --query "CC(=O)Oc1ccccc1C(=O)O" --top-k 5 --no-vectors

# 复现基线基准（写 reports/prototype_benchmark.json 与 .md）
.venv/bin/python -m chemretrieval.cli benchmark

# 图编码器预训练：4 个特征变体的掩码预训练消融
.venv/bin/python scripts/pretrain_graph.py --epochs 60

# 跨模态对齐与结构约束消融（整分子-only checkpoint 同时保留）
.venv/bin/python scripts/train_multimodal.py --epochs 500

# 专用 OCSR 对照（独立环境；首次下载 DECIMER 模型约 285MB）
# uv venv --python 3.12 .venv-ocsr && uv pip install --python .venv-ocsr/bin/python decimer
PYSTOW_HOME="$PWD/.ocsr_cache" .venv-ocsr/bin/python scripts/run_decimer_ocsr.py
.venv/bin/python scripts/evaluate_ocsr_baseline.py

# ORD 真实反应种子、反应编码器与分子–反应匹配
.venv/bin/python scripts/build_ord_reaction_seed.py --out data/reactions/ord_seed
.venv/bin/python scripts/train_reaction_matching.py --epochs 200

# 用真实对齐向量建 FAISS 语义索引
.venv/bin/python scripts/evaluate_semantic_index.py

# v2 协议隔离的 Triplet vs Listwise 重排（query/entity/scaffold 三种留出）
.venv/bin/python scripts/train_reranker_v2.py --epochs 300

# 知识多任务、冻结评测、消融与最终汇总
.venv/bin/python scripts/fetch_pubchem_knowledge.py
.venv/bin/python scripts/train_multitask.py --epochs 300
.venv/bin/python -m chemretrieval.cli knowledge --query "CC(=O)Oc1ccccc1C(=O)O" --data data/sample
.venv/bin/python scripts/train_scaffold_holdout.py
.venv/bin/python scripts/evaluate_frozen.py
.venv/bin/python scripts/train_ablation.py --epochs 500

# 单一 checkpoint 统一模型（entity/scaffold × 3 seeds）及 checkpoint-only 评测
.venv/bin/python scripts/train_chemretrieval_fm.py --epochs 300
.venv/bin/python scripts/evaluate_chemretrieval_fm.py \
  --checkpoint artifacts/chemretrieval_fm/entity_level_seed42.pt

# 全部测试（当前 137 项）
.venv/bin/python -m pytest -q
```

重建数据（需要联网）：

```bash
.venv/bin/python scripts/build_pubchem_sample.py \
  --names data/sample/pubchem_names.txt --out data/sample
.venv/bin/python scripts/make_splits.py
.venv/bin/python scripts/mine_hard_negatives.py
```

## 已实现内容

- **数据层**：`Dataset` JSONL 存储、RDKit 标准化（保留立体化学/盐型的选择显式化）、模态覆盖率、
  按实体与 Bemis-Murcko 骨架分组划分、泄漏检查。规范见 [docs/data_policy.md](docs/data_policy.md)，
  字段见 [docs/data_dictionary.md](docs/data_dictionary.md)，数据源评估见 [docs/data_sources.md](docs/data_sources.md)。
- **检索层**：`MorganEncoder` + Tanimoto 基线；`ExactIndex`（标准化 → canonical SMILES 哈希 → 核验）；
  `SubstructureIndex`（RDKit 图匹配）；`VectorIndex`（FAISS `IndexFlatIP`，NumPy 对照）；
  `ChemRetrievalEngine` 统一返回 `match_type`、`score`、`entity`、`vector`、`sources`。
- **评测层**：`benchmarks/prototype_v1.json` 固定候选库、查询集和相关性规则；
  `reports/prototype_benchmark.{json,md}` 记录指标、最差查询、索引规模与延迟。
- **困难负样本**：按手性/构造异构/同骨架不同取代基/跨骨架高相似分类，并生成任务级
  `negative_for`，确保同骨架相关分子不被误标为相似检索负样本。说明见
  [docs/hard_negatives.md](docs/hard_negatives.md)。
- **图编码器与掩码预训练**：`MolecularGraphEncoder` 输出原子级和图级向量；
  15% 原子/键掩码重建 + dropout 双视图 InfoNCE，含 SMILES/3D 分支消融。
  见 [docs/graph_pretraining.md](docs/graph_pretraining.md)。
- **跨模态对齐**：结构/图片/文本编码器 → 模态适配器 → 共享残差主干；5 个跨模态对的
  InfoNCE + 匹配损失；结构约束版额外加入原子、键、官能团、骨架局部对比和属性约束。
  见 [docs/multimodal_alignment.md](docs/multimodal_alignment.md)。
- **OCSR 对照**：DECIMER 2.8.1 对 28 张结构图预测 SMILES，再做精确/指纹检索；
  见 [reports/ocsr_baseline.md](reports/ocsr_baseline.md)。
- **反应编码器**：ORD 750 条真实反应、454 个唯一产物，`ReactionContextEncoder`
  以反应物图向量 + 条件文本特征匹配产物；见 [docs/reaction_encoder.md](docs/reaction_encoder.md)。
- **索引**：FAISS `IndexFlatIP` 对 4 个模态 gallery 的实际对齐向量建索引，与 NumPy
  top-5 一致；见 [reports/semantic_index_eval.md](reports/semantic_index_eval.md)。
- **重排 v2（P0 修复）**：v1 候选池包含 val/test 实体，已废弃并移除权重；
  `scripts/train_reranker_v2.py` 提供 query/entity/scaffold 三种留出口径，见
  [docs/reranker.md](docs/reranker.md)、[docs/evaluation_protocols.md](docs/evaluation_protocols.md)。
- **多任务与知识关联**：共享图编码器同时训练相似排序/局部结构属性/分子-知识卡；28 条
  PubChem 知识卡（性质、BioAssay、文献、专利）与 SMILES→知识查找 CLI，见
  [docs/multitask_knowledge.md](docs/multitask_knowledge.md)。
- **冻结评测与消融**：entity test 与 scaffold-holdout 未见骨架测试、fingerprint/graph-only/
  OCSR/unified 对比；5 个共享层/局部约束/反应对齐/困难负例变体，见
  [docs/frozen_eval.md](docs/frozen_eval.md)、[docs/ablation.md](docs/ablation.md)。
- **单一 checkpoint 统一模型（P1）**：`ChemRetrievalFM` 一个 282,731 参数 checkpoint
  同时包含共享 trunk、属性头与反应上下文编码器；一个训练器联合五类任务，
  `load_unified_checkpoint` 可只加载该文件并评五类任务。结果见
  [docs/unified_model.md](docs/unified_model.md)、[reports/chemretrieval_fm.md](reports/chemretrieval_fm.md)。
- **P1 数据扩展**：`data/pubchem_100k` 100,000 实体（structure/name/160×160 image/description
  各 100k；description 为属性模板），100k property-only knowledge cards；
  `data/reactions/ord_50k` 70,916 反应；scaffold test 9,322 实体/2,008 未见骨架；
  28 种子的 6 个实体已链接 234 条 reaction 模态（coverage .2143）。见
  [docs/scale_expansion.md](docs/scale_expansion.md)。
- **最终汇总**：[reports/FINAL_REPORT.md](reports/FINAL_REPORT.md) 与
  [reports/artifact_hashes.json](reports/artifact_hashes.json)。

## 种子基线上的实测结果

候选库为 28 个种子实体；相似检索相关性为同 Bemis-Murcko 骨架（不是用指纹阈值反推标签）。

| 任务 | 查询数 | 指标 | 结果 |
| --- | ---: | --- | ---: |
| 精确匹配（含随机非 canonical SMILES） | 56 | Top-1 / MRR | 1.000 / 1.000 |
| 相似检索（同骨架相关性） | 24 | Recall@1 / @5 / @10 | 0.149 / 0.568 / 0.726 |
| 相似检索 | 24 | MRR | 0.964 |
| 子结构（6 条 SMARTS） | 6 | 集合完全一致率 | 1.000 |
| 非法输入回归 | 10 | 明确报错且零结果比例 | 1.000 |

**这些是指纹基线和管线的验收结果，不是已训练统一模型的指标。** 逐查询结果与失败案例见
[reports/prototype_benchmark.md](reports/prototype_benchmark.md)。

### 图预训练 / 跨模态对齐 / OCSR（小样本 smoke）

- 图预训练 60 epoch 后同骨架 Recall@10：graph 0.565、+SMILES 0.556、+3D 0.519、
  +SMILES+3D 0.609，均低于指纹基线 0.726——单 seed、28 实体，**不构成收益结论**。
- 跨模态对齐（500 epoch，test，28 候选库）：whole-molecule-only 的
  structure→image Recall@1/@5/@10 = 0.667/1.0/1.0，structure→description =
  0.0/0.667/1.0；加入结构约束的版本 R@1 全为 0，没有获益。误检样例与全表见
  [reports/multimodal_alignment.md](reports/multimodal_alignment.md)。
- DECIMER OCSR 对照（28 图）：SMILES 有效率 1.0，canonical 精确匹配 0.321，
  Morgan/Tanimoto 检索 Top-1 0.929、Top-5 1.0；val/test 子集指纹检索 Top-1 均为 1.0。
- ORD 反应匹配（test，78 条反应/454 产物 gallery）：反应物+条件→产物
  Recall@1/@5/@10 = 0.705/0.974/0.974，MRR 0.823；产物→反应记录 R@1 0.733。
- FAISS 语义索引（全 28 诊断查询）：六方向 R@1 0.643–0.750。
- v2 重排（协议隔离）：entity-level Top-1 1.0→0.667（Triplet/Listwise）；
  scaffold-level Top-1 1.0→0.333/0；没有提升。query-level 旧数字只可作查询留出。
- 多任务重训（P0）：all-24 相似 R@10 **0.565→0.821**（含训练查询；不是泛化证据）；
  test 功能团 F1 1.0；知识 held-out test R@5 0.333 / R@1 0。
- 统一模型（3 seeds 均值，entity-level test）：跨模态宏 R@1 0.037、相似 R@10 0.770、
  功能团 F1 0.931、knowledge R@5 0.778、reaction R@1 0.585；scaffold-level 跨模态全 0。
  工程统一达成，但未证明优于专用模型，部分任务变差（负结果）。

## 已知限制与下一步

- 种子集只有 28 个实体，用于打通接口与验收，不代表完整多模态语料；实体数据里反应模态仍为 0，
  反应数据独立在 `data/reactions/ord_seed`。
- 反应种子只是 ORD 一个 285KB 分片的 750 条反应，不是完整 ORD/USPTO；排除产率/逆合成用途。
- 对齐模型训练样本只有 22 条、val/test 各 3 条；所有跨模态数字只用于管线验收，
  不是泛化性能，也没有做多 seed 复验。
- 未见骨架跨模态全 0、知识 held-out R@1 0、消融差异≤0.111，统一共享表征目前只有有限正面信号；
  应保留精确/子结构/OCSR/指纹等专用方法。详见 [reports/FINAL_REPORT.md](reports/FINAL_REPORT.md)。
- P1 数据扩展已完成 100k 实体/描述/知识卡、50k+ 反应、5000+测试/500+骨架与多 seed 协议，
  并跑了 100k Morgan/Tanimoto 规模基线（entity-level Hit@1 .797、scaffold-level .725，
  bootstrap CI 见 [reports/scale_fingerprint_baseline.md](reports/scale_fingerprint_baseline.md)）；
  额外跑了 100k GINE 掩码预训练 20 epoch × 3 seeds（entity Hit@1 .685、scaffold .561），
  仍低于指纹基线（[docs/scale_graph_pretraining.md](docs/scale_graph_pretraining.md)）；
  随后 same-scaffold 监督对比 GINE（5ep from pretrain，3 seeds）在冻结 test 上超过 Morgan：
  entity Hit@1 **.9295 vs .7972**，scaffold **.8849 vs .7250**（paired CI 正，gate pass）。
  但 Tanimoto≥.7 相关性上仍低于 Morgan（.316 vs .508）；后续 MSE 蒸馏、score fusion、
  threshold InfoNCE、neighbor-aware hardpos、bit prediction 也未能补上纯 GINE 的差距；
  唯一可行的是 **阈值约束 hybrid rerank**（在 Tanimoto≥.7 候选中用 GINE 排序）；
  entity test same-scaffold **.8991** vs Morgan .7971，Tanimoto≥.7 **.5078 持平**（
  [docs/scale_gine_tanimoto_attempts.md](docs/scale_gine_tanimoto_attempts.md)）；见
  [docs/scale_gine_supervised.md](docs/scale_gine_supervised.md)；
  但 **100k 规模的统一 ChemRetrievalFM 全任务训练尚未开始**；10k rich 卡的
  PubMed 来自 BioAssay summary，另有 90k 仍是 property-only；
  目前 28 实体、3 seeds 的均值/方差仍不足以作统计结论。
- 图像易混淆信号目前是 32×32 灰度余弦代理，不是 OCSR 模型错误结论，需后续用真实模型复核。

## 仓库结构

```text
src/chemretrieval/       数据、指纹、索引、统一检索、基准、困难负样本
src/chemretrieval/encoders/   图、图像、文本、共享主干的神经网络
src/chemretrieval/training/   掩码预训练、对齐、结构约束、losses
scripts/                 数据抓取、划分、困难负样本、预训练、对齐、OCSR 脚本
data/sample/             可追溯的 PubChem 种子数据、覆盖率与划分清单
data/reactions/ord_seed/ ORD 真实反应种子（750 条）、来源 SHA-256、按产物划分
artifacts/              图预训练、对齐（含 whole-molecule-only）、反应匹配、reranker checkpoint
benchmarks/              固定基准协议
reports/                 基准、图消融、对齐、OCSR、反应、语义索引、重排报告
docs/                    数据源、数据政策、数据字典、负样本、对齐、反应与重排说明
tests/                   单元测试与基准回归
```

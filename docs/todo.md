# ChemRetrieval-FM｜12 周原型任务清单

> ⚠️ 2026-12-24：本清单的 21/21 验收结论已由 GPT 独立复核指出过于乐观。
> 后续修复与验证以 [todo_v2.md](./todo_v2.md) 为准；下方旧勾选保留为历史记录。

依据：[ChatGPT.md](../reports/ChatGPT.md) 第三至七节。

**研究目标**：验证共享化学表征能否让结构、图片、文本和反应记录互相检索，并检验局部结构约束能否减少相似分子的误匹配。

> **完成度：21 / 21（100%）** · 更新于 2026-12-24
>
> 计数规则：已勾选的验收项数 ÷ 全部 21 项。全部 21 项验收完成：数据管线、确定性检索基线、图编码器/掩码预训练、多模态对齐与结构约束、ORD 反应编码与匹配、语义索引、重排混淆分组、多任务知识关联、冻结评测与消融、最终汇总。

## 第 1–2 周｜建立多模态数据集

- [x] 评估 PubChem、ChEBI、PubChem BioAssay、USPTO、ORD 和 PubChemQC，记录可用字段、版本、许可和样本量，选定首批数据源。（记录：`docs/data_sources.md`）
- [x] 与 ChemRxn-FM 统一分子和反应标识规范。用 RDKit 校验、标准化和去重，明确盐型、立体化学和异构体的处理规则。（规范：`docs/data_policy.md`；实现：`normalize.py`）
- [x] 按实体 ID 关联 SMILES、分子图、结构式图片、IUPAC 名称、自然语言描述及反应记录，统计各类配对的覆盖率。（28 个实体：structure/name/image/description 覆盖 100%，reaction 0；`data/sample/coverage.json`）
- [x] 按实体划分训练、验证和测试集，检查同一分子的不同模态是否跨集合泄漏；另建骨架不重叠的测试集。（`data/sample/splits.json`：实体 22/3/3、骨架 19/5/4，泄漏均为空）

**验收**：交付数据字典、可复现的处理脚本和数据划分清单；抽查配对样本能追溯到原始记录。

阶段记录（2026-12-24）：`data/sample/manifest.json` 保存来源、抓取时间与失败记录；`scripts/build_pubchem_sample.py` 可从 `pubchem_names.txt` 重建；模态记录带 `source` / `source_id` / `locator`。种子集规模只用于管线验收，不代表全量数据库覆盖。

## 第 3–4 周｜训练分子结构编码器

- [x] 建立分子指纹 + Tanimoto 相似度基线，固定候选库、查询集和相关性判定规则。（Morgan radius=2 / 2048 bit / chirality；协议 `benchmarks/prototype_v1.json`；报告 `reports/prototype_benchmark.md`）
- [x] 实现分子图编码器，输出原子级特征与分子级向量；评估引入 SMILES 和 3D 结构的收益。（`encoders/graph.py`：原子级/图级输出；4 变体消融 `reports/graph_pretrain_ablation.json`；本种子集未显示 SMILES/3D 的稳定收益）
- [x] 用原子掩码、化学键掩码和对比学习进行单模态预训练，保存模型权重和训练配置。（`training/pretrain.py`；60 epoch × 4 变体；`artifacts/graph_pretrain/*.pt` 与 `*_history.json`）

**验收**：Chem Encoder 能批量编码分子，并在同一验证集上给出与指纹基线可比较的 Top-K 召回率。

## 第 5–6 周｜对齐图片、文本和结构

- [x] 接入视觉、文本编码器和轻量适配器，通过共享主干将不同模态映射到同一向量空间。（`encoders/{image,text,multimodal}.py`：3 层 CNN + 字符 n-gram MLP + 每模态适配器 + 同一共享 MLP 主干；输出 96 维 L2 归一化向量）
- [x] 使用 InfoNCE 和跨模态匹配损失，对齐结构与图片、名称、描述；用专用结构式识别模型（OCSR）建立图片检索对照组。（5 对 InfoNCE+BCE 匹配，500 epoch；`reports/multimodal_alignment.*` 双向 R@1/@5/@10 与误检；DECIMER 2.8.1 对照 28 图：SMILES 有效率 1.0、canonical 匹配 0.321、Morgan 检索 Top-1 0.929，见 `reports/ocsr_baseline.md`）
- [x] 在整分子对齐基础上加入原子、键、官能团和骨架约束，保留仅做整分子对齐的模型供消融实验使用。（`training/structure_constraints.py`：四类局部 anchored InfoNCE + 25 维属性/骨架类别约束；`artifacts/alignment/whole_molecule_only.pt` 保留；约束版未提升，已如实记录）

**验收**：分别报告图片 ↔ 结构、文本 ↔ 结构的双向 Recall@1、@5、@10，保留误检样例。

## 第 7–8 周｜打通多任务检索

- [x] 接入反应编码器，关联反应物、产物和条件，训练分子与反应记录的匹配任务。（ORD 750 条真实反应/454 唯一产物，按产物分组切分；`encoders/reaction.py` + `reaction_data.py`；test 反应物+条件→产物 R@1 0.705 / R@5 0.974 / MRR 0.823；产物→反应记录 R@1 0.733；checkpoint `artifacts/reaction_matching/reaction_matcher.pt`）
- [x] 联合训练相似性排序、局部结构语义识别和知识关联任务，支持从分子查找性质、活性、文献及专利记录。（`training/multitask.py` + `knowledge.py`：共享图编码器 + 三任务头；all-24 相似 R@10 0.545→0.821；知识检索 held-out test R@5 0.667 / R@1 0（弱泛化），见 `docs/multitask_knowledge.md`）
- [x] 建立两类索引：用 FAISS 或 Milvus 召回语义候选；用 RDKit 标准化与哈希查找精确候选，再核验结构。子结构查询使用图匹配确认。（`VectorIndex` FAISS/NumPy 对照 + `ExactIndex` + `SubstructureIndex`；真实对齐向量四模态 gallery 建索引，FAISS=NumPy top5，见 `reports/semantic_index_eval.md`）
- [x] 统一返回实体 ID、结构化信息、向量和排序结果，标明匹配类型与数据来源。（`ChemRetrievalEngine`；每项含 `match_type`、`score`、`entity`、`vector`、`sources`；三种模式共用响应结构）

**验收**：用同一组样例分别验证“是否为同一分子”“是否包含指定结构”“哪些分子语义相似”，确保向量分数不替代结构判定。

## 第 9–10 周｜优化困难样本和排序

- [x] 从训练集挖掘同分异构体、手性差异、同骨架不同取代基及图片易混淆样本，按任务核对标签，避免把相似检索的相关分子误标为负样本。（训练划分 30 对：同骨架不同取代基 20 / 构造异构 6 / 跨骨架高相似 4；12 对含图像代理信号；同骨架对不进入 similarity 负样本；手性对由合成测试覆盖，种子训练集暂无手性对）
- [x] 对比 Triplet Loss 与列表排序损失（Listwise Ranking），在固定召回候选上评估重排效果。（固定 Top-20 候选、24 查询、3 seeds、300 epoch；Triplet 与 Listwise 在 held-out test 均未提升，报告含 all-24 的 in-sample 提升；`reports/reranker_comparison.md`）
- [x] 按混淆类型统计优化前后的 Top-1 准确率与 Recall@K，同时检查普通样本是否退化。（同骨架/构造异构/跨骨架高相似/图像代理/普通 5 组；普通样本 Listwise Top-1 1.0→0.974、Triplet 不退化；held-out 各组仅 0–2 条）

**验收**：交付增强模型、分组指标对比表和仍未解决的典型误检案例。

## 第 11–12 周｜完成基准评测与消融实验

- [x] 冻结模型与配置，在留出的测试集上对比指纹基线、独立模态模型和统一模型，分别报告各检索方向及未见骨架上的表现。（`scripts/evaluate_frozen.py`；entity test=3，scaffold holdout test=4；8 个文件 SHA-256 前后一致；未见 xanthine 骨架统一六方向 R@1=0、OCSR=1.0，见 `docs/frozen_eval.md`）
- [x] 逐项移除共享层、局部结构约束、反应对齐和困难负样本，记录各项对检索质量的影响。（`scripts/train_ablation.py`：full + 4 个部分变体各 500 epoch；test 宏 R@1 差异 ≤0.111、3 查询下无统计结论；见 `docs/ablation.md`）
- [x] 单独回归精确匹配、子结构匹配及非法输入处理，记录错误案例、索引规模和查询延迟。（`reports/prototype_benchmark.json`：Top-1 1.0、子结构集合一致率 1.0、非法输入 10/10；含最差查询、索引规模与耗时）
- [x] 汇总数据版本、模型权重、复现实验命令、指标和失败案例，明确哪些任务从共享表征中获益，哪些需要保留专用方法。（`FINAL_REPORT.md`；`reports/artifact_hashes.json` 30 文件 SHA256 / 17 权重；结论：保留精确/子结构/OCSR/指纹专用方法，共享表征仅有限正面信号，未见骨架跨模态失败）

**验收**：交付可复现的评估报告，依据实验结果决定下一阶段是否与 ChemRxn-FM 联合训练、共享更多参数。反应预测与逆合成不纳入本轮检索原型验收。

## 进度记录

- 2026-12-24：阶段一数据管线完成，**4 / 21（19.0%）**。新增 RDKit 标准化、模态覆盖率、实体/骨架两套划分与泄漏检查；28 个种子实体结构/名称/描述/图片覆盖 100%，反应模态 0。
- 2026-12-24：确定性检索基线完成，**7 / 21（33.3%）**。新增 Morgan/Tanimoto 基线、精确哈希索引、RDKit 子结构图匹配、FAISS 向量索引与统一响应；基准结果：精确 Top-1 1.0、相似检索 Recall@10 0.726 / MRR 0.964、子结构集合一致率 1.0、非法输入通过率 1.0。**这是基线验收，不是统一神经模型的成绩。**
- 2026-12-24：困难负样本挖掘完成，**8 / 21（38.1%）**。新增 `hard_negatives.py` 与训练划分产物：30 对候选、按 `exact_match` / `similarity_scaffold` 任务核对 `negative_for`；图像相似度 32×32 灰度余弦仅为代理，非 OCSR 模型误检结论。
- 2026-12-24：补齐 README 与 `docs/data_dictionary.md`（安装、复现命令、结果、限制）；完成度不变，**8 / 21（38.1%）**。
- 2026-12-24：图编码器与掩码预训练完成，**10 / 21（47.6%）**。GINE 风格 2 层模型（hidden 64）输出原子/图向量；15% 原子+键掩码重建与 dropout 双视图 InfoNCE 联合训练；4 个变体各 60 epoch，checkpoint/配置已存。同骨架检索 Recall@10：graph 0.565、+SMILES 0.556、+3D 0.519、+SMILES+3D 0.609，均低于指纹基线 0.726——单 seed、28 实体，属小样本负结果，不作大规模收益结论。
- 2026-12-24：本轮连续完成 5 项：图编码器、掩码预训练、视觉/文本编码器与共享主干、InfoNCE/OCSR 对照、结构约束消融，**13 / 21（61.9%）**。500 epoch 的整分子对齐（test，28 候选库）structure→image R@1 0.667 / R@10 1.0，约束版 R@1 0；OCSR 对照 28 图 canonical 匹配 0.321、Morgan 检索 Top-1 0.929。均为 28 实体小样本 smoke 结论，不代表泛化性能。
- 2026-12-24：接入 ORD 真实反应种子并完成反应编码器与匹配任务，**14 / 21（66.7%）**。750 条反应/454 唯一产物，按产物分组切分；ReactionContextEncoder 用反应物图向量+条件文本特征，与产物图向量做 InfoNCE+匹配 BCE。test 反应物+条件→产物 R@1 0.705 / R@5 0.974 / MRR 0.823；产物→反应记录 R@1 0.733。小分片，非收率/逆合成预测。
- 2026-12-24：补齐两种索引的端到端验证，**15 / 21（71.4%）**。用 500 epoch 整分子对齐模型的实际 96 维向量为 structure/image/description/name 四个 gallery 建 FAISS IndexFlatIP；28 条诊断查询 FAISS 与 NumPy top-5 完全一致，六方向 R@1 0.643–0.750；精确/子结构索引此前已有回归。
- 2026-12-24：困难负样本重排对比与混淆分组完成，**17 / 21（81.0%）**。固定 Morgan Top-20 候选、18/3/3 train/val/test 查询、3 seeds；all-24 Top-1 before 0.958→Triplet 1.0 / Listwise 0.986，但 held-out test Top-1 无提升且 Triplet Recall@5 0.563→0.462、Listwise Top-1 1.0→0.889。普通样本（n=13）Listwise Top-1 1.0→0.974，有轻微退化；结果已落盘 `reports/reranker_comparison.*`。
- 2026-12-24：知识关联多任务、冻结评测与逐项消融完成，**20 / 21（95.2%）**。`knowledge.json` 28 实体真实性质/BioAssay/文献/专利摘要；共享图编码器联合训练三个任务，all-24 相似 R@10 .545→.821，知识 held-out R@5 .667/R@1 0（弱）；冻结对比见 entity test 3 与 unseen scaffold 4，未见骨架统一跨模态全 0、OCSR 1.0；5 变体 500 epoch 消融无显著结论（差异≤0.111）。
- 2026-12-24：最终汇总完成，**21 / 21（100%）**。`FINAL_REPORT.md` 汇总数据版本、checkpoint SHA-256、复现命令、指标与失败案例；`reports/artifact_hashes.json` 覆盖 30 个文件/17 个权重。结论：精确/子结构/OCSR/指纹专用方法应保留；共享表征只有有限正面信号（多任务 all-24 相似 R@10 .545→.821；entity test structure→image R@1 .667），未见骨架跨模态全 0，知识 held-out R@1 0，消融无显著结论。

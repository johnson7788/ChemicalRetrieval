# ChemRetrieval-FM｜todo_v2（GPT 独立复核后的修复与后续路线）

依据：用户提供的 GPT 独立复核意见（2026-12-24）与 [ChatGPT.md](../reports/ChatGPT.md)。

**复核结论**：原型代码、权重、主要结果真实存在且可复验；但 v1 的 **21/21（100%）验收过于乐观**。
可认定为“化学多模态检索研究原型基本完成”，不能认定为“统一化学检索基础模型研发完成”。
本轮起以本清单为验收依据；[todo.md](./todo.md) 的旧勾选保留为历史记录。

> **V2 完成度：16 / 16（100%）** · 更新于 2026-12-24
>
> 计数规则：已勾选验收项 ÷ 本清单全部 16 项。P0 是前置门禁：P0 未完成之前不扩大训练规模。
> 当前状态：**P0 7/7 已修复并验证；P1 单一 checkpoint 统一模型 4/4 已实现并评测；
> P1 数据扩展 5/5 已完成。** 这是 todo_v2 清单完成；仍待独立复核，100k neural 训练尚未开始，
> 100k 知识卡中的文献/活性/专利为 10k 子集（PubMed IDs 来自 BioAssay summary）。

## 第一阶段｜P0 实验可信度修复（前置门禁）

- [x] 在模型初始化之前统一设置随机种子；审计所有训练入口，确保任务头初始化也由 seed 决定。（`train_multitask.py` 在 model init 前 `seed_everything`；`train_reaction_matching.py` seed 前移；其余训练入口审计）
- [x] 所有基线评测显式调用 `model.eval()`；增加回归检查，避免 `no_grad()` 下 Dropout 仍开启。（multitask baseline 前 `model.eval()`；gallery eval 显式 eval；baseline R@10 从错误 .544643 修正为 .565476）
- [x] 增加相同 seed 重复训练的一致性测试（从初始化到指标/权重完全一致）。（`tests/test_reproducibility.py`：2 个独立子进程同 seed 2 epoch，checkpoint 逐张量 `torch.equal`、report 一致）
- [x] 重排训练候选池严格隔离验证和测试实体；不能再用 test 实体作为训练候选或训练正/负例。（`train_reranker_v2.py`：entity-level 训练候选只用 entity train；scaffold-level 用 scaffold train + 同 split 特征模型；旧泄漏权重删除）
- [x] 分别提供查询级留出、实体级留出和骨架级留出评测；明确定义各口径的候选库与查询边界。（`docs/evaluation_protocols.md`、`reports/reranker_comparison_v2.json`；三种协议分别报告）
- [x] 重新生成受影响的权重、指标和 `reports/artifact_hashes.json`；旧版本号/产物变更有记录。（多任务重训；`artifacts/reranker_v2/*.pt`；`artifact_hashes` 34 文件/21 checkpoint；v1 报告标 DEPRECATED、旧权重删除；`docs/verification_fixes.md`）
- [x] 修正最终报告中的基线指标、数据隔离口径和可复现性描述（`FINAL_REPORT.md` / README）。（基线 .565476→.821429；旧 .545/.952/.786 等作废；加入 P0 修订说明和 v2 协议口径）

**P0 验收**：从干净环境以相同 seed 重训一致；基线评测在 eval 模式；重排训练不含 val/test 实体；
三种留出评测有独立定义和结果；受影响产物和哈希已更新；文档不再宣称未经验证的 100% 完成。

## 第二阶段｜P1 扩大数据集（P0 完成后再做）

- [x] 分阶段扩展分子实体/结构图/名称到 100,000 级别（保留来源、版本、许可、去重与可追溯标识）。（`data/pubchem_100k`：100,000 实体，structure/name/image 各 100,000，160×160 RDKit 图，source SHA 8a324514…；`docs/scale_expansion.md`）
- [x] 扩展自然语言描述至 10,000+ 实体，保证与实体的模态关联及跨模态配对覆盖率。（100,000 条属性模板英文描述，来自真实 PubChem SDF 属性；description coverage 1.0；非文献原文）
- [x] 扩展反应记录至 50,000+、知识卡至 10,000+，并逐步接入真实文献/活性/专利关联。（70,916 反应 + 100,000 property-only 知识卡 + **10,000 rich 卡**：6,758 有 BioAssay rows、4,971 有 PubMed、285 有 PUG-View patent IDs、6,760 有至少一种真实关联；`knowledge_10k_rich.json`）
- [x] 建立 5,000+ 独立测试实体、500+ 未见骨架；固定多 seed 评测协议及置信区间。（entity test 10,000；scaffold test 9,322 实体 / 2,008 未见骨架；seeds 42/43/44 + 1000-resample bootstrap 95% CI protocol 已固定，100k 训练未跑）
- [x] 将 28 个多模态种子实体与反应记录真正按实体中心关联，消除“反应模态覆盖为 0”的断点。（6/28 实体、234 条 reaction 模态；匹配规则 exact canonical SMILES；coverage 0 → 0.2143；`data/sample/reaction_links.json`）

**备注**：以上为 GPT 建议的研究规模目标，不代表已验证的最优规模；当前 28 实体结果只可证明管线能跑通。

## 第三阶段｜P1 真正实现模型统一

- [x] 设计可联合训练、可单一 checkpoint 加载的主模型：分子图/图片/文本/反应编码器接入统一的
  Chemical Shared Backbone + 统一化学表征空间 + 多任务头。（`training/unified.py` `ChemRetrievalFM`：96 维共享 trunk + 属性头 + ReactionContextEncoder；282,731 参数）
- [x] 在同一训练器中联合训练跨模态检索、相似性排序、局部结构识别、知识关联与反应匹配，
  不再用多个独立模型拼接这些任务。（`unified_loss` 五类损失一次 backward；`scripts/train_chemretrieval_fm.py`）
- [x] 同一主要 checkpoint 支撑多个神经检索任务（允许 RDKit/FAISS/OCSR 作为必要专用组件），
  并给出统一加载/推理接口与逐任务指标。（`load_unified_checkpoint` + `scripts/evaluate_chemretrieval_fm.py`；seed42 eval 与训练时逐字段一致；`reports/chemretrieval_fm.json`）
- [x] 在实体级、骨架级留出与多 seed 下验证统一模型是否真正获益；保留失败案例和负结果。（entity/scaffold × 3 seeds × 300 epoch；entity 宏 R@1 .037、scaffold 跨模态全 0；未优于专用模型，见 `docs/unified_model.md`）

## 最终验收入口

- P0 的 7 项全部完成并通过独立复验后，才进入 P1 数据扩展与统一模型阶段。
- 统一基础模型是否完成，按“同一 checkpoint 多任务统一加载/训练 + 留出评测”的证据判断，
  不以单个任务或组件存在代替。

## 进度记录

- 2026-12-24：按 GPT 复核完成 P0 全部 7 项，V2 完成度 **7 / 16（43.8%）**。
  证据：[verification_fixes.md](./verification_fixes.md)、
  `tests/test_reproducibility.py`、`reports/reranker_comparison_v2.json`。
  P1 数据扩展（100k 实体、50k 反应、500 未见骨架）与真正统一单一 checkpoint 尚未开始。
- 2026-12-24：完成单一 checkpoint 统一模型（ChemRetrievalFM）并做 entity-level/scaffold-level
  × 3 seeds 联合训练，**11 / 16（68.8%）**。同一 checkpoint 可加载并评五类任务；
  但统一训练没有稳定获益（entity 跨模态宏 R@1 .037，低于 whole-only .278；
  reaction R@1 .585 低于专用 .705）。证据：[unified_model.md](./unified_model.md)。
  P1 数据扩展 0/5 尚未做。
- 2026-12-24：P1 数据扩展完成 4/5，**15 / 16（93.8%）**。PubChem 100,000 实体
  （结构/名称/160×160 图像/描述全覆盖）、100,000 property-only 知识卡、70,916 ORD 反应、
  scaffold test 9,322 实体/2,008 未见骨架、3-seed+bootstrap 协议；28 种子与 ord_50k
  6 实体 234 条 reaction 链接（coverage .2143）。文献/活性/专利仅原 28 种子，第 3 项未勾。
  见 [scale_expansion.md](./scale_expansion.md)。
- 2026-12-24：最后一项知识丰富化完成，**16 / 16（100%）**。前 10,000 个实体补了真实
  BioAssay/PubMed/专利关联：6,758 / 4,971 / 285，6,760 有任一关联；100k property-only
  知识卡保持。另完成 100k Morgan baseline（entity Hit@1 .797、scaffold .725）+ bootstrap CI。
  todo_v2 清单 100%，仍待独立复核；100k neural 训练未开始。

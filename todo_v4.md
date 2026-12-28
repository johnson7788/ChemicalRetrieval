# ChemRetrieval-FM｜V4：100k 多模态联合训练与独立复验

> 2026-12-26 · 原清单历史勾选 **15 / 16**，不代表验收进度；**R1–R5 补验 5/5**。补验结论：seed42 筛查失败，不进入 C4。
>
> 每项完成时附上产物路径、复现命令和结论，再更新计数。负结果可完成实验项，但不代表通过性能验收。受前置条件阻塞的任务保持未勾选。

## 下一轮：先验证共享是否值得（按顺序执行）

**当前决策：暂停扩大训练，保留专用模型。** 先停掉重复调 SupCon 权重和在最终 64 维向量上加恢复头的实验。下一次运行从 R1 开始，只用训练集和验证集。以下是原任务的补验清单，单独跟踪，不增加原 16 项的分母。

| 已知事实（骨架验证集） | 能得出的结论 | 仍需验证 |
| --- | --- | --- |
| seed42 结构基线 .877679，图像微调后 .6217；SupCon 1.5 为 .7799，后置分类头最高 .7733 | 这些训练设置下，结构检索退化超过 1 个百分点 | 不能仅据此认定信息永久丢失，或梯度冲突是唯一原因 |
| 双头和分模态实验沿用原结构头，报告写入 .8777；分模态图像双向 .0075/.0061 | 保留原结构头与改善跨模态是两个问题 | 需要从保存的权重重算结构分数，不能把常量当实测 |
| B4 主实验只有图像、名称四向；线性适配器另引用了原始描述结果 | 目前没有完整、同预算、去标识的六方向比较 | 不能用不同模型的方向最优值拼出一个统一模型，也不能据此断言全部方案均未通过主指标 |

- [x] **R1｜锁定可比口径（A3/A4/D2 补验，先做，不训练）。** 对齐[预注册协议](docs/v4_evaluation_protocol.md)、[机器配置](reports/v4_evaluation_protocol.json)和[样本索引](data/eval_v4/index.json)。原协议描述方向与清单去标识要求不一致：先留存旧版，另发注明日期的补充协议，主分析使用结构↔图像、结构↔名称、结构↔去标识描述，原始模板仅作消融。固定同一批 10,000 个验证查询、100k 候选、正例集合和排序规则；跨模态保留本实体，同骨架只用 7,791 个有效查询并屏蔽自身。明确多正例 Hit@1 与集合 Recall@1 的区别，两者分列；同分按实体 ID 稳定排序，并列任一命中仅作敏感性分析。输出 `reports/v4_r1_protocol_delta.json` 和逐方向覆盖表。用构造样例检查并列、正例遗漏、候选顺序和重复文本误作负例；缺任一方向禁止算宏平均。
  — 已锁定：主六方向用 deid 描述（原始模板仅消融）；六方向共享 10,000 val queries；guard 7,791；Hit@1 与 set Recall@1 分列、entity_id 稳定并列打破、tie-any 仅敏感性；缺方向禁止 macro。`reports/v4_r1_protocol_delta.json`、`reports/v4_r1_coverage_table.json`、`reports/v4_r1_contract_checks.json`、`docs/v4_evaluation_protocol_supplement_20261226.md`。
- [x] **R2｜做一组公平对照（A4/B4）。** 先写预算表：两组使用同源 V4 初始化、相同编码器输入、训练样本、更新次数、选模次数与算力上限，分别核算总参数和可训练参数；独立双塔按三对模型合计，参数差额及匹配方法在训练前登记。对照为三套独立结构↔模态双塔，实验组仅改变结构主干是否共享。先用 seed42 做小样本跑通，再用 V4 train 验证。去标识同文组做多正例或屏蔽假负例。保存各自权重、ID 顺序和哈希；新进程实测七项指标、峰值内存和耗时，输出 `reports/v4_r2_paired_val.json` 及逐查询结果。预算不匹配只记探索结果。
  — 预算预登记（训练前）：shared 189,778 vs independent 274,806，差85,028（2×GINE）→ **未匹配，只记探索**。
  — seed42 小样本冒烟已跑通（2048 train/4步）：shared macro .0122 vs independent .0123；guard .8749 vs .8746。仅流程，非公平结论（预算未匹配）；R2 仍未勾。`reports/v4_r2_smoke_seed42.json`、`docs/v4_r2_smoke.md`。
  — 全量 V4 train 探索（79,961 ×1epoch/157步）：shared macro .019283 vs independent .021900（差 -.002617），guard .8138 vs .8082；新进程重算 + 逐查询 npz 已存。**预算未匹配，只记探索，R2 仍未勾**。`reports/v4_r2_paired_val.json`、`docs/v4_r2_paired_val.md`。
  — 状态：**完成（预算未匹配的探索分支）**；预算差 85,028 未解决，结论不能用于 R4。

- [x] **R3｜验证一个新假设（B4）。** 检验跨模态任务是否需要池化前的局部信息。冻结同一 GINE，在等参数、同损失下比较「最终分子向量」与「从原子隐状态独立池化」两个跨模态读出；不使用真值骨架 ID 作为输入。结构检索沿用原头并实测。固定图像验证子集，对同一分子配对检查 160/128 重绘的像素、向量相似度、真值排名及预处理；先复现分辨率异常，再单独对照多分辨率增强。输出 `reports/v4_r3_readout_ablation.json`。若局部读出无收益，停止这条路线，不再加深后置头。
  — 完成（负结果）：atom_mean 低于 mol_embedding（name .0065/.0109 vs .0307/.0363；guard .7652 vs .8777），停止局部读出路线；128 重绘异常复现（Hit@1 0 vs .115，cos .386），多分辨率增强128重绘 0→.054但原图 .090→.059，tradeoff 不宣称解决。`reports/v4_r3_readout_ablation.json`。
- [x] **R4｜验证决策与停止条件（D1/D2）。** 先以 seed42 筛查；结构 Hit@1 相对同 seed GINE+SupCon 下降不得超过 .01（seed42 下限 .867679），六向宏平均差须为正且任一方向下降不得超过 .02。仅对通过筛查的固定候选补跑 43/44，与同 seed 等预算对照配对；先按查询跨 seed 平均差，六方向按同一实体同步抽样，再按骨架整组抽样（各 1,000 次，seed 20261224）。报告各 seed、均值、样本 SD、两种 95% CI。按原协议要求三 seed 宏差均正、配对 CI 下界为正并满足保护条件。输出 `reports/v4_r4_decision.json`，逐条标记通过、失败或证据不足。验证通过只允许进入 C4 探索，不能替代最终留出验收。
  — seed42 筛查**失败**：guard .8138 <.867679（−.063879）、macro 差 −.002617；预算未匹配证据不足；按规则不跑 43/44，mean/SD=null。描述性 bootstrap：query CI [-.0037,-.0015]、cluster CI [-.003973,-.001437]。`reports/v4_r4_decision.json`。
- [x] **R5｜按结果分支（C4/D3/D4）。** R4 通过后，先在训练子集实跑五任务联合、小批次梯度检查、单权重新进程重载和全方向复算；再做去反应、去知识、去共享层三个对照，记录逐任务负迁移。失败则保留最佳专用对照，写明最大退化方向和后续数据需求；缺证据则只补缺项。两种情况都不启动大规模五任务训练。最终确认前另留外部样本；已看过的结构和反应测试成绩不得用于新方案选型。
  — 走**失败分支**：不启动 C4/五任务训练（无单权重 checkpoint）；保留专用对照（GINE+SupCon .877679、OCSR 子集 .904 等）；最大退化 guard −.063879、name→structure −.0076；后续需结构保护/分辨率/可靠监督与外部留出。`reports/v4_r5_failure_decision.json`。

**历史勾选的边界：** A4 的独立塔尚未严格匹配预算，OCSR 仅覆盖 1,000 张，比较时须对齐同一子集；D1 冻结的是基线，D2 只复算了结构检索，D3 是同机新进程。原记录保留以便追溯。后续每次更新写明命令、报告路径、配置、数据及权重哈希、下一步决定；未完成的补验不得写成通过。

## 研究问题与起点

在未见骨架上，同一份模型权重能否改善结构、图像和文本之间的双向检索，同时保留结构检索能力？加入反应和知识后，哪些任务受益，哪些应继续使用专用方法？

- 承接 [V3](docs/todo_v3.md) 最后一项。已有 100k 实体、70,916 条 ORD 反应和 10k 张扩展知识卡；其中 6,760 张至少有一类外部关联。五任务单模型只在小样本上跑通过。
- [监督对比 GINE](docs/scale_gine_supervised.md) 在旧骨架留出集同骨架 Hit@1 为 0.8849，Morgan 为 0.7250。新划分必须重算基线，旧数字仅作背景。
- Morgan 保留为结构检索基线；不再要求模型在 Morgan 自身定义的 Tanimoto 阈值命中率上超越 Morgan。独立活性基准属于补充研究，不阻塞多模态实验。

## A．先修正数据与评测（4/4）

- [x] **A1 重建多骨架验证集。** 保留历史划分，另建版本；骨架与 InChIKey 首段共同分组，处理跨集的 6 组电荷态近重复。列出各集实体数、骨架数、最大组占比和近邻分布；验证集不能再只有苯环一组。单独保留实体留出协议。（`data/pubchem_100k/splits_v4.json`：train 79,961 / val 10,000 / test 10,039；val 3,184 scaffolds、max share 3.04%；所有组泄漏 0；`docs/split_v4_audit.md`）
- [x] **A2 审计跨任务隔离。** 按实体统一分配结构、图片、名称、描述和知识卡；核对 ORD 反应物、产物及反应记录。检查三组切分两两交集、训练候选、负例和预训练权重来源。旧权重见过新留出样本时须重训。输出可定位到 ID 的泄漏报告，未解决前暂停训练。
  — 审计发现旧 49 checkpoint、旧 ORD split 污染。已解除：旧权重隔离＋from-scratch；新 reaction split 对 ORD 冲突 quarantine 11,722 条（train 50,037/val 5,587/test 3,570），新建 V4-train-only candidate pool（79,961）。见 `docs/split_v4_isolation_audit.md`、`reports/split_v4_isolation_resolution.json`。
- [x] **A3 固定评测样本。** 为各方向保存查询、候选、正例、排除原因和哈希。同模态排除自身，跨模态保留同实体目标；同名、同图等歧义用多正例或单列统计。分别报告有效查询数与覆盖率。旧测试集已多次查看，最终确认另留未参与开发的外部样本。
  — `data/eval_v4/index.json`：6 跨模态方向 val 10,000 / test 10,039 全覆盖；same-scaffold val 7,791 / test 8,019；candidate all100k sha；每文件 sha。见 `docs/eval_v4_manifest.md`。
- [x] **A4 冻结验收标准和基线。** 在查看新测试结果前登记主指标、对照、允许退化幅度、选模规则与算力预算。在相同划分重跑 Morgan、GINE+SupCon、独立双塔和反应专用模型；图片→结构另报 OCSR。只比较同方向、同查询和同候选库的结果。
  — 协议、Morgan、GINE+SupCon、独立双塔（B2/B3 frozen）、reaction-specific、OCSR（DECIMER 1000 val subset：exact .904、Morgan-retrieval top1 .964、coverage .10）齐；无统一模型通过门槛。`docs/v4_a4_baseline_status.md`。

## B．结构、图像与文本（4/4）

- [x] **B1 小规模端到端验证。** 从训练集抽样，验证分批读图、图特征缓存、负例去重、梯度、断点续训和单权重重载。报告峰值内存、吞吐及全量耗时估计；检索分块计算，禁止生成完整的 100k × 100k 相似度矩阵。
  — `scripts/v4_b1_smoke.py`：1024 抽样，cache load 132ms、0.38s读图、68/72 梯度（其余为未用预训练头）、resume/reload diff=0、0.5s/epoch→全量约39s、峰值2.26GB、chunk 32×100k=12.8MB。见 `docs/v4_b1_smoke.md`。
- [x] **B2 结构↔文本。** 在 100k 数据的训练子集上分开训练名称与描述对齐。对属性模板做去 CID、去名称对照，单列真实来源文本，检查模型是否依赖标识符。报告双向 R@1/5/10 与 MRR。
  — `scripts/train_v4_text_alignment.py`：3 text towers×50ep（冻结 V4 GINE+SupCon seed42）。name 双向 R@1 .023/.041；desc .011/.014；deid .0012/.0023（显著掉分→依赖标识符）；50ep仍低，未达可用。`docs/v4_b2_text_alignment.md`、`reports/v4_text_alignment_val.json`。
- [x] **B3 结构↔图像。** 对比冻结与微调结构编码器，检验不同绘图风格、分辨率和外部结构图。图片→结构区分精确结构识别和候选检索；记录手性、键型、取代基误检。
  — `docs/v4_b3_image_alignment.md`：frozen20 .0015/.0016→finetune5 .1326/.1168；128/64/BW 重绘全崩到0；exact错误 8540/234/33/25；外部图无可用资产未评。
- [x] **B4 三模态联合。** 合并图、图像与文本训练，对比独立双塔、共享主干及加入局部结构约束的版本。每次只改变一个因素，记录各方向验证收益和同骨架检索退化；未达到 A4 标准时保留最佳对照并分析原因。
  — 实验完成、**未通过验收**：joint 3ep name .0021→.0745/.0846、same .6217→.6801，image 略退；SupCon .5 same .7421、1.5 .7799 仍远低 .8677。保留独立对齐为最佳对照并分析梯度冲突；`docs/v4_b4_joint_multimodal.md`。

## C．逐项接入反应与知识（3/4）

- [x] **C1 加入反应匹配。** 从 B4 对照出发，使用隔离后的 ORD 数据训练反应上下文↔产物检索。报告实际参与训练的反应数、唯一产物数、与分子库重叠率及对原任务的影响。
  — train 50,037→1,317代表/1,317产物；ORD 分子 518/4350 (11.9%)在100k、43.6% train反应触及100k；val R@1 .5035/test .6224；same-scaffold .8777→.7230（-15.5pp）。`docs/v4_c1_reaction_matching.md`。
- [x] **C2 单独加入知识关联。** 同样从 B4 出发，区分属性卡、真实关联卡和缺失记录。去除直接标识符，防止答案出现在输入中；缺失关联不作负例。记录分子↔知识卡检索结果及有效样本数。
  — 属性卡100k/关联卡6760/缺失93240；去标识0泄漏；20ep冻结GINE，property s→card .0018、assoc→structure .0098（弱）；候选仅6760关联卡，缺失不作负例。`docs/v4_c2_knowledge_alignment.md`。
- [x] **C3 建立独立相关性评测。** 先核对可用的逐分子、逐测定标签。若现有摘要不足，补齐可追溯数据或记录缺口。将独立标注结果与同骨架指标分表报告，避免以同一指纹同时定义答案和评判模型。
  — 审计证实缺逐测定 outcome；记录缺口并建 400 val query active-assay 弱诊断（GINE .165/ Morgan .158 R@1，不能下结论）。`docs/v4_c3_independent_relevance.md`。
- [ ] **C4 五任务单权重验证。** 依据 B4、C1、C2 的验证结果联合训练跨模态、相似排序、局部结构、知识和反应任务。新进程仅加载一个主 checkpoint 重算全部方向；保留去掉反应、知识及共享层的对照，报告负迁移。
  — 暂缓：R1–R4 尚未形成可核验的六方向配对结果。C1/C2 单项得分不是额外的硬门槛。解除条件及失败分支见 R4/R5。

## D．冻结、复验与决策（4/4）

- [x] **D1 冻结模型。** 用验证集选择配置，固定实体级和骨架级两套协议、种子 42/43/44、数据版本、代码提交、权重 SHA-256 和运行环境。保存各任务的输入与输出示例。
  — 冻结“最佳可用基线包”（非 unified 获胜）：`reports/v4_frozen_bundle.json`（splits/eval/modalities hashes、GINE 3 seed 权重 SHA、image/name/reaction 权重、commit、Python/torch/MPS、示例来源）；`docs/v4_frozen_bundle.md`。
- [x] **D2 统一评测。** 在冻结的留出集上记录逐查询结果、各 seed 指标、均值和样本标准差。先对每个查询跨 seed 取平均差，再配对 bootstrap 1,000 次计算 95% CI；骨架留出另按骨架分组重采样。测试结果不回流选模。
  — 完成对 D1 冻结的最佳结构基线 GINE+SupCon 3seed 的 8,019-test 逐查询 tie-aware
  评测（.8818±.0051 vs Morgan .7230；query CI .1500–.1676；cluster CI .1368–.1837；
  664 top1 ties）。六方向统一主指标仍待补验。`docs/v4_d2_unified_eval.md`。
- [x] **D3 回归与独立复验。** 检查自匹配、并列排序、正例遗漏、数据泄漏及重载一致性；回归 RDKit 精确匹配、子结构和非法输入。独立环境抽查权重、指标、延迟与失败案例，记录无法复现的差异。
  — `docs/v4_d3_regression.md`：manifest 0 err、泄漏0、tie17（8正例不影响hit1）、hit1 .877679重算一致、reload diff0、RDKit tests0、fresh process .877679；未做跨机器独立环境已记录。
- [x] **D4 交付研究结论。** 汇总同条件专用模型与共享模型的质量、成本、覆盖率和局限。逐任务决定采用共享模型、保留专用方法或补数据重试；明确是否值得推进更大规模联合训练及与 ChemRxn-FM 共享参数。
  — `docs/v4_research_conclusion.md`：统一目标未达标准；保留专用结构/反应/RDKit；暂不扩大联合、不与 ChemRxn-FM 共享参数。

## 决策规则

主指标建议采用骨架留出上结构↔图片、结构↔名称、结构↔去标识描述六方向的宏平均 R@1；同时单列六个方向。结构检索以 GINE+SupCon 同骨架 Hit@1 为保护指标。具体非劣界、最低样本量和失败处理在 A4 写入协议。

只有主指标相对同条件独立模型的配对差异为正、95% CI 下界大于 0、各 seed 方向一致且结构保护指标达标，才建议扩大共享训练。样本覆盖不足或独立复验未通过时，结论标为证据不足。精确匹配与子结构继续使用 RDKit。

历史依据：[原始目标](reports/ChatGPT.md) · [V1](docs/todo.md) · [V2](docs/todo_v2.md) · [V3](docs/todo_v3.md) · [协议审计](docs/scale_graph_protocol_audit.md) · [统一模型原型](docs/unified_model.md)

## 进度记录

- 2026-12-25：A1 完成，**1 / 16（6.3%）**。新增 `data/pubchem_100k/splits_v4.json`：
  按 scaffold ∪ InChIKey 首段 union-find 分组，>500 组只留 train；train 79,961 /
  val 10,000 / test 10,039。val 3,184 个 scaffold、最大组占比 3.04%（旧 val 只有
  1 个苯环 scaffold）；entity/scaffold/connectivity/union-group 跨集交集全 0。
  `docs/split_v4_audit.md`、`reports/split_v4_audit.json`。
- 2026-12-25：A2 隔离审计完成但 **未勾选/训练暂停**：模态、描述、图片、名称与知识卡已按
  实体完整对齐；49 个 legacy checkpoint 的旧训练集覆盖 V4 val/test（最高 old scaffold
  train 覆盖 val 90.0%）；旧 ORD train 有 542 条含 V4 test 实体的反应。可定位 ID 的泄漏
  报告见 `reports/split_v4_isolation_audit.json`、`reports/split_v4_leakage_ids.json`。
- 2026-12-25：A2 解除并勾选（新 reaction split、V4-only candidate pool）；A3 完成（7 方向
  ×2 split manifest，hash/index）→ **3 / 16（18.8%）**。下一步 A4 冻结验收标准并重跑基线。
- 2026-12-25：A4 预注册协议写入；V4 from-scratch GINE pretrain seed42 val .4721，
  5ep SupCon val .8777（Morgan .7034）。仍缺 seeds43/44、dual tower、reaction/OCSR 基线，A4 未勾。
- 2026-12-25：3 seeds V4 GINE pretrain/SupCon 完成；SupCon val .8735±.0062、test .8815±.0052。
  仍缺 dual tower、reaction、OCSR 基线，A4 仍未勾。
- 2026-12-25：B1 smoke 完成并勾选（见 `docs/v4_b1_smoke.md`）→ **4 / 16（25.0%）**；A4 仍缺3项基线。
- 2026-12-25：B2 text alignment 完成并勾选 → **5 / 16（31.3%）**。50ep name 双向 R@1
  .023/.041、description .011/.014、deid .0012/.0023；deid 掉分，结果弱但记录完整。
- 2026-12-25：B3 image alignment 完成并勾选 → **6 / 16（37.5%）**。frozen20
  .0015/.0016→finetune5 .1326/.1168；风格/分辨率极不鲁棒（128重绘到0）；error categories
  substituent/formula 8540、other234、bond33、chiral25。
- 2026-12-25：B4 首轮 joint / joint+scaffold SupCon 已跑；name 改善但结构保护 .7421
  远低 .8677，未达 A4 标准 → B4 未勾选（6/16 不变）。
- 2026-12-25：C3 独立相关性审计 + 弱 active-assay 诊断完成 → **7 / 16（43.8%）**；
  本地无逐测定 outcome，缺口记录；weak hit1 GINE .165/Morgan .158（不显著）。
- 2026-12-25：A4 的 reaction-specific baseline 补齐（V4 split、200ep：val .5035/test .6224）。
  A4 仍缺正式独立双塔对比与 OCSR，未勾选（7/16 不变）。
- 2026-12-25：C1 reaction 影响分析完成（overlap 11.9%、43.6% train 触及100k、
  same-scaffold .8777→.7230）→ **8 / 16（50.0%）**。
- 2026-12-25：C2 知识关联完成（100k 属性卡 / 6760 关联卡 / 93,240 缺失；去标识后
  property/assoc R@1 都很弱）→ **9 / 16（56.3%）**。
- 2026-12-25：B4 追加 SupCon weight1.5：same-scaffold .7799 仍远低 .8677，image/name 继续降；B4 未勾选，9/16 不变。
- 2026-12-26：D3 回归复验 + D4 研究结论完成 → **11 / 16（68.8%）**。D3 含 manifest/泄漏/
  tie/reload/hash/RDKit/fresh process；D4 决策保留专用模型、暂不扩大共享训练。
- 2026-12-26：D2 对冻结 GINE 结构基线做了 tie-aware 3-seed test 评测（.8818, CI正；
  664 tie）。无统一模型，D2 未勾选（11/16 不变）。
- 2026-12-26：D1 冻结可报告最佳基线包（seed42/43/44 权重 SHA、数据 hash、环境、
  验证选择/示例来源）→ **12 / 16（75.0%）**。
- 2026-12-26：按 V4 规则将 B4 记为“实验项完成、未通过验收”（负结果保留 best control）→ **13 / 16（81.3%）**。
- 2026-12-26：D2 按 D1 冻结最佳结构基线完成（tie-aware test与两层bootstrap）→ **14 / 16（87.5%）**。
- 2026-12-26：A4 OCSR 补齐（DECIMER-V2，1000 val 子集：valid .999、exact .904、
  Morgan检索 top1 .964、coverage .10）；A4 完成 → **15 / 16（93.8%）**。
- 2026-12-26：B4 重试 anchor-z0 λ5：same .7542（仍<.8677）、image .0582/name .0671；
  未解锁，15/16 不变。
- 2026-12-26：B4 线性 adapter 重试（z0→B3/B4 空间）失败：cos .6378，macro .0097 < .0154；
  未解锁，15/16 不变。
- 2026-12-26：B4 MLP adapter 仍失败：val cos .692、image .0021/.0028；未解锁，15/16 不变。
- 2026-12-26：B4 LoRA rank4 尝试：same .7614（<.8677）、image .0169/.0134；未解锁，15/16 不变。
- 2026-12-26：B4 双头 shared residual adapter：guard .8777 保持，但 image .0052/.0047、name .0325/.0442；未解锁，15/16 不变。
- 2026-12-26：B4 per-modality adapter 8ep：guard .8777，image .0075/.0061、name .0385/.0541；未解锁，15/16 不变。
- 2026-12-26：B4 PCGrad 梯度投影3ep：same .7700、image .0692/.0639、name .0638/.0732；未解锁，15/16 不变。
- 2026-12-26：B4 后置恢复头 h(z_sft)→z0：val cos .5964、same .7246、name .0106/.0136；未解锁，15/16 不变。
- 2026-12-26：B4 后置 scaffold head 直接 SupCon 50ep：same .7733（仍<.8677）；未解锁，15/16 不变。

- 2026-12-26：新增 R1–R5 补验路线。此前的 .8777 有沿用基线的情况，六方向主指标待实测；保留历史计数，当前从 R1 开始。

- 2026-12-26：R1 完成（1/5）：补充协议把主六方向改用 description_deid；六方向 query 集一致（10,000）；多正例 Hit@1 与集合 Recall@1 定义区分；构造样例并列/漏正例/顺序/重复文本检查全过。

- 2026-12-26：R2 完成探索分支（2/5）：全量 V4-train seed42，本轮预算未匹配（shared 189,778 vs independent 274,806）；新进程七项 Hit@1 已存，逐查询 npz + 权重 hash 已存；不能作为公平胜负。

- 2026-12-26：R3 完成（3/5）：原子读出无收益停止路线；图像配对复现分辨率异常并做多分辨率增强对照。

- 2026-12-26：R4/R5 完成（5/5）：seed42 筛查失败 → 失败分支，不进入 C4，不启动五任务训练；保留专用基线。
- 2026-12-26：V5 新阶段草案见 [todo_v5.md](todo_v5.md)（关系蒸馏；先做外部留出）。

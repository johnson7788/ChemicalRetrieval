# P1 数据扩展：100k 实体、100k 知识卡、70,916 反应

生成日期：2026-12-24。脚本：`scripts/build_pubchem_scale.py`、
`scripts/add_scale_text_modalities.py`、`scripts/build_ord_reaction_scale.py`、
`scripts/link_sample_reactions.py`；协议：`data/pubchem_100k/evaluation_protocol.json`。

## 1. 结果总览（对应 todo_v2 第 2 阶段）

| 目标 | 结果 | 证据 |
| --- | --- | --- |
| 分子实体/结构/名称 100,000 级别 | **100,000 实体**；structure/name/image 各 100,000 条，覆盖 100% | `data/pubchem_100k/manifest.json`、`coverage.json` |
| 结构图片 | **100,000 张 300×300→本轮统一 160×160** RDKit 2D PNG | `data/pubchem_100k/images/`（100,000 文件） |
| 自然语言描述 10,000+ | **100,000 条**（由 PubChem SDF 真实属性模板生成；非文献原文） | `modalities.jsonl` description = 100,000 |
| 知识卡 10,000+ | **100,000 张 property-only 知识卡 + 10,000 张 rich 卡**（6,758 assay / 4,971 PubMed / 285 专利） | `knowledge.json`、`knowledge_10k_rich.json` |
| 反应 50,000+ | **70,916 条 ORD 反应**，2,121 唯一产物，2,263 唯一反应物 | `data/reactions/ord_50k/manifest.json` |
| 独立测试实体、未见骨架 | entity test **10,000**；scaffold test **9,322 实体 / 2,008 未见骨架** | `data/pubchem_100k/splits.json` |
| 多 seed + 置信区间协议 | **seeds 42/43/44 + 1000-resample percentile bootstrap 95% CI**（protocol 预留，100k 训练尚未跑） | `evaluation_protocol.json`、`retrieval/metrics.py::bootstrap_ci` |
| 28 种子与反应按实体关联 | **6/28 实体、234 条 reaction 模态链接**（21.4%，原 0） | `data/sample/reaction_links.json` |

## 2. 数据来源与版本

### PubChem 100k

- 来源：`https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/CURRENT-Full/SDF/Compound_000000001_000500000.sdf.gz`
  （PubChem Compounds SDF bulk snapshot；NCBI/NLM public data；逐条保留 PubChem 归属）。
- 源文件 338,896,350 字节，SHA-256 `8a32451440a50f8921cc9b5b284f49f287489d3850dcae30e1726b53a87843ad`；
  下载于 2026-12-24，缓存 `.data_cache/pubchem/sdf_part0.sdf.gz`（gitignored）。
- 扫描前 119,117 条 SDF 记录，接受 100,000 个唯一实体；过滤：multi_component 18,971、
  missing_name 124、duplicate_inchikey 10、invalid_smiles 11。
- 模态 400,000 条：structure 100k / name 100k（IUPAC 名）/ image 100k /
  description 100k。实体 split 80,000 / 10,000 / 10,000；
  scaffold split 74,577 / 16,101 / 9,322（总 18,078 scaffold，train-test 0 泄漏）。
- 图像为 RDKit 从 isomeric SMILES 生成的 160×160 2D 图（原 28 样本仍为 300×300）。
- description 是英文模板从真实 PubChem 属性生成（formula、MW、XLogP、TPSA、HBD/HBA、
  RotatableBonds），**不是文献 excerpt**；100k 全量 knowledge 是 property-only 卡；
  前 10,000 另有 rich 卡补 BioAssay/PubMed/专利（见第 7 节）。原 28 实体的完整
  PUG-View 卡仍在 `data/sample/knowledge.json`。
- 审计：100,000 entity_id / InChIKey / canonical SMILES 全唯一；无缺失 name、MW、
  formula；100,000 条 description 长度 min 235 chars / mean 313 chars，无重复 (entity, modality) key；
  `Dataset.load` + `validate()` 0 error。

### ORD 反应 70,916

- 来源：Open Reaction Database `open-reaction-database/ord-data` 的 48 个小 shard
  （前 48 个按 list size 排序，累计 8.42MB parquet），许可 CC-BY-SA-4.0；
  每文件 path/SHA-256 记录在 `data/reactions/ord_50k/source_files.json`。
- 70,916 条（提取 70,916、去重后仍 70,916）；2,121 唯一产物、2,263 唯一反应物；
  含温度 66,861、含溶剂 68,874、含 yield 25,873（不是全部，仅记录可得字段）。
- 按产物 canonical SMILES 分组：reaction train/val/test = 60,167 / 6,285 / 4,464，
  product 1697 / 212 / 212；无产物跨 split 泄漏。原 `ord_seed` 的 750 条保留独立。

### 28 种子反应关联

- 规则：`canonical SMILES` 严格等于 ord_50k 的 reactant 或 product；共匹配 6/28 实体、234 条唯一反应
  （Benzoic Acid 12、Benzaldehyde 8、Toluene 1、Phenol 96、Aniline 116、Glycine 1）。
- 234 条 `reaction` modality 已写入 `data/sample/modalities.jsonl`，
  `data/sample/reactions.jsonl` 含 234 条 linked ReactionRecord，`coverage.json` 的
  reaction 覆盖从 0 变为 **0.2143**。这是可见覆盖，不是强行给 22 个无反应实体造链接。

## 3. 100k 规模的评测协议（prospective）

- 三种口径继续沿用 `docs/evaluation_protocols.md`；100k 数据的新划分：
  entity-level test 10,000 实体，scaffold-level test 9,322 实体 / 2,008 未见骨架。
- seeds 42/43/44；除 seed 外同配置，模型选择只用 val；不得用 test 选超参。
- 报告：每个 seed 指标 + across-seed mean/SD（n=3）；每条 query 的 metric 用
  **1000-resample percentile bootstrap, seed 20261224, 95% CI**（`bootstrap_ci`）。
- `data/pubchem_100k/evaluation_protocol.json` 固定上述口径；**大规模训练/评测尚未开始**，
  所以没有 100k 模型指标，不能把这些 split 的存在当成模型质量证据。

## 4. 明确没做到的

- 没有在 100k 上训练任何 neural 模型（本轮目标为数据扩展；3-seed 协议已固定待用）。
- 100k 全量知识卡仍只有真实结构属性；其中 **10,000 张 rich 卡**已接入真实 BioAssay/PubMed/专利
  （见第 7 节）；其余 90,000 张仍是 property-only。
- 描述为属性模板，不是文献语料；图像为 RDKit 2D，不是实验图。
- 100k 来自一个 500k SDF 分片的首批合格记录（按 CID 顺序），存在快照/顺序偏置；
  不是完整 PubChem，也不宣称代表化学空间。

## 5. 复现

```bash
.venv/bin/python scripts/download_pubchem_sdf.py
.venv/bin/python scripts/build_pubchem_scale.py --limit 100000 --image-size 160 --workers 8
.venv/bin/python scripts/add_scale_text_modalities.py
.venv/bin/python scripts/make_splits.py --data data/pubchem_100k --seed 42
.venv/bin/python scripts/build_ord_reaction_scale.py
.venv/bin/python scripts/link_sample_reactions.py
.venv/bin/python -m pytest -q
```

## 6. 额外：100k Morgan/Tanimoto 规模基线（2026-12-24）

`scripts/evaluate_scale_fingerprint.py`；报告 `reports/scale_fingerprint_baseline.json/md`。
候选为全部 100k 结构（排除自身），正向标签为同 Bemis-Murcko 骨架，只有存在正例的查询纳入。
全部计算 39 秒；1000-resample bootstrap seed 20261224。

| 范围 | eligible query | Hit@1（95% CI） | Hit@5 | Hit@10 | MRR@10 | micro Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| entity-level | 8,754 / 10,000 | .797 [.789, .806] | .932 | .953 [.949, .958] | .856 [.850, .862] | .000863 |
| scaffold-level | 7,944 / 9,322 | .725 [.716, .734] | .915 | .946 [.941, .950] | .806 [.799, .813] | .012692 |

- 这是**确定性指纹基线**，不是 100k 神经模型成绩，也不是统一模型结果。
- 100k 的 same-scaffold 正向集合严重不平衡：entity-level eligible 查询平均 7,538 个正例
  （__ACYCLIC__ / 苯环等大骨架组），所以 micro Recall@10 很低；标题指标采用 Hit@k / MRR@10。
  单成员骨架无正例的查询被排除（entity 1,246、scaffold 1,378）。
- 100k neural 模型训练仍然没有做；这份基线只说明数据、切分和检索评测可以规模运行。

## 7. 10,000 张 rich knowledge cards（最后一项）

脚本 `scripts/fetch_scale_knowledge.py`；文件 `data/pubchem_100k/knowledge_10k_rich.json`
（11MB，10,000 records），统计 `knowledge_10k_rich_stats.json`。
对象是 100k 实体列表的前 10,000 个（确定性顺序，CID 顺序）。

| 真实关联 | 有该关联的卡数 | 占 10k |
| --- | ---: | ---: |
| BioAssay activity rows | 6,758 | 67.6% |
| PubMed IDs（来自 BioAssay summary 的 PubMed ID 列） | 4,971 | 49.7% |
| PUG-View Patents 列出的 patent ID | 285 | 2.85% |
| 至少一种（活性/PubMed/专利） | 6,760 | 67.6% |

- 活性：同一 endpoint 的 `assaysummary` 批量查询（200 CIDs/批），统计 outcome counts 和
  active assay samples；40,000+ 行一个批次时出现截断/控制字符，脚本用 `strict=False`
  或递归二分 batch + 缓存解决。文献：`PubMed ID` 列（**不是 PUG-View 的 Literature heading
  全量引文**；未对 10k 逐 CID 再查 Literature）。
- 专利：逐 CID PUG-View `heading=Patents`（8 并发，10,000 请求）；记录的是 PUG-View listed
  identifiers，不是完整专利数。有 285 个 CID 至少列出一个 patent id。
- 3,240 张没有查到活性/PubMed/专利，仍是 property-only；没有编造关联。
- 复现：`.venv/bin/python scripts/fetch_scale_knowledge.py --limit 10000`；缓存
  `.knowledge_cache_scale/` gitignored，可断点续跑。

## 8. 额外：100k GINE 掩码预训练（2026-12-25）

`scripts/train_scale_graph.py`；见 [docs/scale_graph_pretraining.md](scale_graph_pretraining.md)。
每 scope 只用其 train 图从零预训练 20 epoch × seeds 42/43/44，然后同一 100k gallery 做
same-scaffold retrieval（与第 6 节相同的 eligible 查询）。

| scope | mean Hit@1 | mean Hit@10 | mean MRR@10 | 指纹 Hit@1 |
| --- | ---: | ---: | ---: | ---: |
| entity-level | .685 ± .006 | .816 ± .005 | .728 ± .006 | .797 |
| scaffold-level | .561 ± .010 | .756 ± .009 | .622 ± .010 | .725 |

**负结果**：100k GINE 掩码预训练没有超过 Morgan 指纹基线。后续 same-scaffold 监督对比
GINE 已超过（见 [scale_gine_supervised.md](scale_gine_supervised.md)）；仍待做 100k 统一全任务训练。

# 数据字典与文件约定

## `data/sample/` 目录

| 文件 | 内容 |
| --- | --- |
| `manifest.json` | `schema_version`、实体/模态/反应计数、文件映射、`metadata`（抓取时间、查询名、失败记录、来源、许可说明） |
| `entities.jsonl` | 每行一个 `MoleculeEntity` |
| `modalities.jsonl` | 每行一个 `ModalityRecord`（名称、描述、图片等） |
| `reactions.jsonl` | 每行一个 `ReactionRecord`；当前为空 |
| `images/*.png` | PubChem 结构图 300×300，模态记录的 `value` 为相对目录路径 |
| `coverage.json` | `Dataset.coverage()` 输出 |
| `splits.json` | 实体/骨架划分、seed、骨架对照与泄漏检查 |
| `hard_negatives_train.jsonl` | 训练划分的困难负样本（每行一对 query/candidate） |
| `pubchem_names.txt` | 种子实体查询名列表，重建脚本输入 |
| `ocsr_decimer_predictions.json` | DECIMER 2.8.1 对 28 张结构图的预测；含版本、图像 sha256、predicted_smiles、耗时与错误 |

## `MoleculeEntity`

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `entity_id` | string | 数据集内唯一 ID，当前为 `pubchem:CID<number>` |
| `canonical_smiles` | string | RDKit canonical isomeric SMILES；默认保留立体化学与盐型 |
| `inchi_key` | string | 跨库对照/阻塞辅助；同一性最终以 canonical SMILES 哈希核验 |
| `name` | string \| null | 常用名（`Title`） |
| `iupac_name` | string \| null | PubChem IUPACName |
| `molecular_formula` | string \| null | 分子式 |
| `molecular_weight` | float \| null | 分子量 |
| `properties` | object | 物化属性字典，如 `XLogP`、`TPSA`、`HBondDonorCount` |
| `source` | string \| null | 主来源，如 `PubChem` |
| `source_id` | string \| null | 来源内标识，当前为 CID |

## `ModalityRecord`

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `entity_id` | string | 必须指向存在的实体 |
| `modality` | string | `structure` / `name` / `description` / `image` 已入库；`property` / `reaction` 为预留扩展位 |
| `value` | string | 模态内容；图片为相对数据目录的路径 |
| `source` | string \| null | 这条记录的上游来源（如 ChEBI 描述） |
| `source_id` | string \| null | CID 等来源标识 |
| `locator` | string \| null | 原始 URL 或定位符 |

## `ReactionRecord`

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `reaction_id` | string | 数据集中唯一 |
| `reactants` / `products` | string[] | 标准化 reaction participant SMILES |
| `conditions` | object | 温度、溶剂、催化剂等（自由字典） |
| `source` / `source_id` | string \| null | 来源与来源 ID |

当前 `reactions.jsonl` 为空；ORD/USPTO 接入前不得声称反应覆盖。

## `manifest.json`

```json
{
  "schema_version": 1,
  "entity_count": 28,
  "modality_record_count": 140,
  "reaction_count": 0,
  "files": {
    "entities": "entities.jsonl",
    "modalities": "modalities.jsonl",
    "reactions": "reactions.jsonl"
  },
  "metadata": {
    "name": "chemretrieval-pubchem-seed",
    "retrieved_at": "…",
    "query_names": ["aspirin", "…"],
    "failures": [],
    "sources": ["PubChem PUG-REST", "PubChem PUG-View"]
  }
}
```

`Dataset.load` 要求 `schema_version == 1`，缺失或未知版本会报错。

## `coverage.json`

```json
{
  "entity_count": 28,
  "modality_records": 140,
  "reaction_count": 0,
  "modality_coverage": {
    "structure": {"records": 28, "entities": 28, "fraction": 1.0},
    "image": {"records": 28, "entities": 28, "fraction": 1.0}
  },
  "modality_pair_coverage": {
    "image+name": {"entities": 28, "fraction": 1.0}
  }
}
```

`modality_coverage` 始终包含约定的全部 6 个模态（缺失则为 0）；`fraction` 的分母是实体数。
配对键按字母排序（如 `image+name`、`name+structure`）。

## `splits.json`

包含 `seed`、`fractions`、`entity_split`、`scaffold_split`、`scaffold_by_entity`、`checks`、`summary`。
`entity_split` 的 train/val/test 为 22/3/3；`scaffold_split` 为 19/5/4。
`checks.entity_split.entity_leaks`、`checks.scaffold_split.scaffold_leaks` 当前均为空列表。

## 基准与负样本产物

- `benchmarks/prototype_v1.json`：固定 seed、候选库范围、Top-K、相关性规则、6 条子结构 SMARTS、非法输入测试。
- `reports/prototype_benchmark.json`：完整逐查询记录、指标、耗时、索引规模、失败案例。
- `reports/hard_negatives_train.json`：`params`、`label_policy`、`counts`、`pairs`；
  每对含 `query_id`、`candidate_id`、`tanimoto`、`relationship`、`same_scaffold`、
  `image_similarity`、`negative_for`、`categories`。

## 模型与训练产物

- `artifacts/graph_pretrain/{graph,graph_smiles,graph_3d,graph_smiles_3d}.pt`：
  `model_config`、`pretrain_config`、`state_dict`、逐 epoch `history`。
- `artifacts/alignment/whole_molecule_only.pt`：仅整分子对齐消融基线；
  `with_structural_constraints.pt` 含 `constraint_state_dict` 与相同格式的
  `model_config`/`structure_model_config`/`alignment_config`/`scaffold_vocab`。
- `reports/multimodal_alignment.json`：每个变体的 val/test 双向检索；
  `validation_retrieval_gallery28.directions` 与 `test_retrieval_gallery28.directions`
  的每个方向含 `recall@1`、`recall@5`、`recall@10`、`mrr`、`errors`（Top-1 误检样例）。
- `reports/ocsr_baseline.json`：`n_images`、`valid_smiles_rate`、
  `exact_canonical_match_rate`、`fingerprint_retrieval_top1_accuracy`、`by_split`、
  `failure_examples`、`details`。
- `reports/reaction_matching.json`：`dataset`（含 ORD source SHA256 与 split）、
  `reaction_context_to_product.{val,test}`、`product_to_reaction`、`top1_errors`。
- `reports/semantic_index_eval.json`：`indexes`（每个模态的 dim/gallery/build_ms/FAISS=NumPy）、
  `directions`（FAISS 语义检索 R@1/@5/@10/MRR）。
- `reports/reranker_comparison_v2.json`：三种留出协议 (`protocols.query_level_leave_out`,
  `entity_level_holdout`, `scaffold_level_holdout`) 的定义、查询数、pool_positive_counts、
  `baseline_fingerprint`、`methods.{triplet,listwise}`（3 seed）。v1
  `reports/reranker_comparison.json` 标 DEPRECATED，仅作审计。

## 反应数据与模型产物

- `data/reactions/ord_seed/reactions.jsonl`：750 条 ORD 反应；每条为 `ReactionRecord`
  JSON（`reaction_id`、`reactants`、`products`、`conditions`、`source`、`source_id`）。
  `conditions` 含 `temperature_c`、`solvents`、`catalysts`、`reagents`、`yield_percent`。
- `data/reactions/ord_seed/manifest.json`：源 URL、SHA-256、CC-BY-SA 许可、
  `split_reaction_counts`、`split_product_counts` 与条件覆盖统计。
- `data/reactions/ord_seed/splits.json`：按 `reaction_id` 与产品 canonical SMILES 的划分。
- `artifacts/reaction_matching/reaction_matcher.pt`：ReactionMatchingModel 的
  `state_dict`、`reaction_config`、`graph_config`、`train_config` 与训练 history。
- `artifacts/reranker_v2/{query_level_leave_out,entity_level_holdout,scaffold_level_holdout}_{triplet,listwise}.pt`：
  PairwiseScorer 权重、protocol、feature_names、feature_mu/feature_sd、
  training_query_ids、train_candidate_universe。旧 `artifacts/reranker/` 的泄漏权重已删除。

## P1 统一模型产物

- `artifacts/chemretrieval_fm/{entity_level,scaffold_level}_seed{42,43,44}.pt`：
  `ChemRetrievalFM` 单 checkpoint 完整 `state_dict`（structure/image/text/adapters/shared_trunk、
  attribute_head、reaction_encoder）及 structure/multimodal/unified config、protocol、seed。
- `reports/chemretrieval_fm.json`：两协议 × 3 seed 的 loss、逐任务 eval、
  `mean_std`，以及 `docs/unified_model.md` 引用的 negative results。
- `reports/chemretrieval_fm_checkpoint_eval.json`：仅从 `entity_level_seed42.pt` 加载的
  `evaluate_unified` 输出，用于验证单一 checkpoint 可完成五类任务。

## P1 数据扩展产物

- `data/pubchem_100k/{entities,modalities}.jsonl`：100,000 PubChem 实体与 400,000 条
  structure/name/image/description 模态；`manifest.json` 记录源 SDF SHA、扫描/过滤统计；
  `images/` 100,000 张 160×160 RDKit 2D PNG；`knowledge.json` 100,000 property-only 卡；
  `splits.json` 的 entity 80k/10k/10k，scaffold 74,577/16,101/9,322（2,008 test scaffolds）；
  `evaluation_protocol.json` 固定 seeds 42/43/44 与 bootstrap 95% CI 协议。
- `data/reactions/ord_50k/{reactions.jsonl,splits.json,manifest.json,source_files.json}`：
  70,916 条 ORD 反应（48 个小 shard，源文件 SHA 在 `source_files.json`），按产物分组
  60,167/6,285/4,464。
- `data/sample/reaction_links.json` 与 `modalities.jsonl` 的 234 条 reaction 模态：
  6/28 种子实体按 canonical SMILES 与 ord_50k 的实体中心链接（coverage .2143）。

## 检索响应契约

`SearchResponse.to_dict()`：

```json
{
  "query": "…",
  "mode": "exact | similarity | substructure",
  "query_standardized": "…",
  "results": [
    {
      "entity_id": "pubchem:CID2244",
      "match_type": "exact",
      "score": 1.0,
      "entity": {"canonical_smiles": "…", "inchi_key": "…", "properties": {}},
      "vector": [0.0, 1.0, "…2048 维…"],
      "sources": ["ChEBI", "PubChem"]
    }
  ],
  "errors": []
}
```

非法输入返回 `errors`（`INVALID_SMILES` / `INVALID_SMARTS` / `INVALID_MODE` / `INVALID_TOP_K`），
且 `results` 为空；不会静默当成“没有命中”。`include_vectors=False` 时 `vector=null`。

# V4 跨任务隔离审计（A2，审计完成、训练暂停）

脚本：`scripts/audit_split_v4_isolation.py`；报告：`reports/split_v4_isolation_audit.json`；
可定位到 ID 的泄漏列表：`reports/split_v4_leakage_ids.json`。

## 对齐

V4 `scaffold_split_v4`：train 79,961 / val 10,000 / test 10,039；三对实体交集为 0。
每个 split 的 structure、name、image、description 模态实体数都等于该 split 实体数
（train 319,844 条、val 40,000、test 40,156；unknown=0）；100k `knowledge.json` 覆盖全部
100k，rich 知识卡 test 1,010（val? 见 json）。**按实体切分会对齐所有模态与知识卡**。

## 发现：旧权重污染 V4 val/test

| 旧来源 | n | ∩ V4 val | ∩ V4 test |
| --- | ---: | ---: | ---: |
| old entity train | 80,000 | 8,021 | 8,047 |
| old entity val | 10,000 | 965 | 990 |
| old entity test | 10,000 | 1,014 | 1,002 |
| old scaffold train | 74,577 | 9,005 | 8,781 |
| old scaffold val | 16,101 | 0 | 0 |
| old scaffold test | 9,322 | 995 | 1,258 |
| sample entity train (22) | 22 | 1 | 4 |
| sample scaffold train (19) | 19 | 1 | 1 |

- 旧 entity train 覆盖 V4 val 80.2% / test 80.5%；旧 scaffold train 覆盖 90.0% / 87.5%。
- 49 个 legacy checkpoint（15 个 artifact 目录：sample-scale 与 `scale_*`）都基于这些旧
  划分或其对齐的预训练权重 → **V4 不能复用，不能当初始化，需从 V4 train 从零重训**。
- 100k 上目前没有 V4 candidate/negative 池；旧 `data/sample/hard_negatives_train.jsonl`
  属于 sample split，不能用于 V4。必须在 A3 从 V4 train 构造。

## 发现：旧 ORD 反应划分污染 V4 实体

- 70,916 条 ORD 反应，4,350 个唯一分子；其中 **518** 个与 100k 实体 canonical SMILES 相同：
  V4 train 466 / val 23 / test 29。
- 包含任一 V4 val 实体的反应 1,160 条；包含 V4 test 实体的反应 551 条。
- **旧 ORD train 中仍有 542 条包含 V4 test 实体、856 条包含 V4 val 实体**。
  旧 ORD split 是独立按产物切分的，与 V4 未对齐；必须重建 V4 反应隔离（或先从旧
  train 排除这些反应）后才能用于 V4 训练。

## 决定

按 V4 A2“未解决前暂停训练”：**V4 当前没有开始任何神经网络训练**。
解除条件：
1. 放弃旧 49 个 checkpoint 作为 V4 评测/初始化的依据，从 V4 train 重新预训练；
2. 重建与 V4 一致的 ORD 反应 split / 隔离训练候选（至少删除 542 条冲突）；
3. 从 V4 train 重新生成 candidate/negative 池。

## 解除记录（A2 完成）

- 新建 `data/reactions/ord_50k/splits_v4.json`：以 scaffold/connectivity 命中 V4 val/test
  判冲突，共 quarantine **11,722** 条（旧 train 10,130）；保留 train 50,037 / val 5,587 /
  test 3,570。product 跨 split 交集 0；reactant 共享仍存在（常见试剂，记录在审计中）。
- 新建 `data/pubchem_100k/v4_candidate_pool.json`：只取 V4 train 79,961 个候选
  （sha256 `8bcfa830…11b4d`），旧 sample 负例被拒绝使用。
- 旧 49 checkpoint 全部标记隔离，V4 必须从随机初始化和 V4 train 重训。
- 审计与解除：`reports/split_v4_isolation_audit.json`、
  `reports/reaction_split_v4_audit.json`、`reports/split_v4_isolation_resolution.json`。

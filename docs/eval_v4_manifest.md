# V4 固定评测样本（A3）

生成：`scripts/build_v4_eval_manifests.py`；索引：`data/eval_v4/index.json`。
候选库：`data/eval_v4/candidate_library.json`（all 100k，ids sha256
`4e82bf71…fcb5e5`，文件 sha256 `d9962127…4380`）。

| direction | val valid / 10000 | test valid / 10039 |
| --- | ---: | ---: |
| structure_to_name | 10000 | 10039 |
| name_to_structure | 10000 | 10039 |
| structure_to_description | 10000 | 10039 |
| description_to_structure | 10000 | 10039 |
| structure_to_image | 10000 | 10039 |
| image_to_structure | 10000 | 10039 |
| structure_to_structure_scaffold | **7791 (77.91%)** | **8019 (79.88%)** |

- 每个 `data/eval_v4/{direction}_{split}.json` 保存 query_ids、positives、
  excluded（及原因）、valid_query_count、coverage、候选库 sha 等；index 记录各文件 sha256。
- 跨模态候选库是 all 100k，**保留同实体目标**（不同模态）；same-scaffold 方向
  **排除自身**，无其它同骨架候选的 query 记入 excluded。
- `name` 有 22 个重复值、55 个实体，但全部在 train（val/test 的 multi_positive=0）；
  description 和 image 值/哈希全唯一。未来若出现重复，按同值 entity 组作为 multi-positive。
- 说明：`description` 仍是含 CID/名称的原始模板文本；B2 必须另建去标识版本后再评估。
- `scaffold_split_v4.test` 仅计算了划分数，不用于调参；冻结后最终评估。

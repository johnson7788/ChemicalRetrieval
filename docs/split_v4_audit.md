# V4 多骨架划分审计（A1）

实现：`scripts/make_split_v4.py`；文件：`data/pubchem_100k/splits_v4.json`；
审计：`reports/split_v4_audit.json`。旧 `data/pubchem_100k/splits.json` 未修改。

## 方法

- 先按 **同一 Bemis-Murcko scaffold 或同一 InChIKey 首段（connectivity block）** 做 union-find，
  得到 18,030 个组（原 18,078 个 scaffold 中合并了 48 个，以消除 6 组电荷态跨集）。
- >500 实体的超大组只进 train（例如 `__ACYCLIC__` 19,791、苯环 16,101、萘 1,177 等）；
  其余组按 `sha256("v4-split:42:"+anchor_entity_id)` 确定性排序，依次填满 val≈10,000、test≈10,000，
  剩余回 train。`scaffold_split_v4` 的划分完全不重叠（train 79,961）；
- `entity_split` 原样复制旧版（80,000/10,000/10,000），保留为 **entity-level 独立协议**，
  不用于声称未见骨架泛化。

## 规模与骨架

| split | 实体 | scaffold 数 | union 组数 | 最大 scaffold 组 | 最大组占比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 79,961 | 11,948 | 11,920 | 19,791 | 24.75% |
| **val** | **10,000** | **3,184** | 3,176 | **304** | **3.04%** |
| **test** | **10,039** | **2,946** | 2,934 | **373** | **3.72%** |

旧 scaffold val 为 16,101 条、仅 1 个 scaffold（`c1ccccc1`）；新 val 有 3,184 个 scaffold，
不再是单骨架集合。旧 test 9,322 保持不变在旧文件。

## 泄漏检查（train/val、train/test、val/test 三对）

`shared_entities = 0`、`shared_scaffolds = 0`、`shared_connectivity_blocks = 0`、
`shared_union_groups = 0`。因此旧版 6 组电荷态跨集近重复已被分组消除。

## 近邻分布（Morgan top1 to train）

| split | n | median | p90 | max | ≥.9 | ≥.8 | ≥.7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| val | 10,000 | .560 | .761 | 1.0 | 347 (3.47%) | 724 (7.24%) | 1,865 (18.65%) |
| test | 10,039 | .551 | .750 | 1.0 | 304 (3.03%) | 670 (6.67%) | 1,637 (16.31%) |

仍存在指纹近邻 (max Tanimoto=1)，**新的骨架隔离不等于无近重复**；后续报告需同时呈现以上分布，
并在 A4 决定如何处理（如额外近重复过滤/分层报告）。

## 复现

```bash
.venv/bin/python scripts/make_split_v4.py --seed 42 --cap 500
```

# 数据与标识规范（ChemRetrieval-FM 基线）

## 分子身份

1. 输入 SMILES 先经 RDKit 解析、sanitize、`RemoveHs`，再输出 canonical isomeric SMILES。
2. **默认保留立体化学**：一对对映体/非对映体有不同 canonical SMILES 与不同 `smiles_hash`，不合并。
3. **默认保留盐型**：不自动取最大片段、不去电荷。需要“母体分子”视图时显式调用 `standardize_smiles(..., strip_salts=True, neutralize=True)`，并把该视图作为单独标记，不覆盖原始分型。
4. **不默认互变异构归一化或中和**，避免把不同质子化/互变异构态误判为同一实体；后续若要合并必须建立独立字段与人工抽查。
5. `inchi_key` 仅用于精确检索的阻塞候选和跨库对照；最终同一性以 RDKit canonical isomeric SMILES 哈希（SHA-256）核对。这样可避免 InChIKey 标准化层带来的碰撞或标准态差异被当作等价。
6. 非法/空 SMILES 或超过 5000 字符的输入明确报错（`InvalidStructureError`），不进入索引，也不返回静默空结果冒充“没有命中”。

## 实体与模态记录

- `entity_id` 使用命名空间：`pubchem:CID<number>`；同一 CID 只对应一个实体，名称/描述/图片通过 `entity_id` 关联。
- 模态：`structure`（canonical SMILES）、`name`、`description`、`image`、`property`、`reaction`。每条 `ModalityRecord` 带 `source`、可选 `source_id` 和 `locator`。
- 图片 `value` 为相对数据目录的路径，`locator` 为原始 URL；缺图不会制造空占位。
- 反应使用 `ReactionRecord`：标准化的反应物/产物 SMILES 列表 + 条件字典 + 来源。本轮种子集反应模态为空。

## 数据划分

- **实体划分**：按 entity_id 分组随机划分 train/val/test；同一实体及其所有模态只能落在一个 split。
- **骨架划分**：用 Bemis-Murcko 骨架（去立体化学）分组，保证同一骨架的实体整体分到同一个 split；测试集与训练集骨架不重叠。无环分子统一用 `__ACYCLIC__` 组隔离。
- 固定随机种子 `seed=42`，保存 split 清单；泄漏检查函数返回跨 split 的实体和骨架列表。

## 数据版本

- 数据集目录 `data/sample/` 下必须有 `manifest.json`（schema_version、实体/模态/反应计数、抓取时间与源）。
- 任何更改标准化规则的提交都应更新 `docs/data_policy.md` 并重跑覆盖率与泄漏检查。

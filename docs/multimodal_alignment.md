# 多模态对齐、结构约束与消融（第 5–6 周）

实现：`src/chemretrieval/encoders/{graph,image,text,multimodal}.py`、
`src/chemretrieval/training/{alignment,structure_constraints,losses}.py`；
训练脚本：`scripts/train_multimodal.py`；报告：`reports/multimodal_alignment.{json,md}`。

## 模型

- **结构**：前序预训练 MolecularGraphEncoder（hidden 64）输出原子与分子级向量。
- **图片**：3 层 GroupNorm CNN（64×64 灰度，16/32/64 通道，global average pooling）。
- **文本**：字符 n-gram hashing（512 维，含词 token）+ 可训练 2 层 MLP。
- **适配器**：每种模态一个 LayerNorm → Linear(64→96) → GELU → Dropout。
- **共享主干**：同一个残差 MLP（96→128→96）处理所有模态 token，输出 L2 归一化到 96 维共享空间。
  三个编码器接入适配器，再通过同一个共享主干；不存在模态专属的最终头。

## 对齐训练

- 数据：`entity_split.train` 22 实体；val 3；test 3；seed=42。
- 图像/文本/结构特征均由同一实体的 `entity_id` 对齐：名称取第一条 name 记录，
  描述取第一条 description；图特征复用 60 epoch 图预训练的 `graph.pt` 权重。
- 5 个跨模态对：结构–图片、结构–描述、结构–名称、图片–描述、图片–名称。
- 损失：对称 **InfoNCE**（temperature 0.07）+ 0.5 × **跨模态匹配损失**
  （对角为正、非对角为负的 BCE-with-logits）。对五种方向取平均。
- 训练 500 epoch（AdamW lr 2e-3, weight_decay 1e-4, batch 22）。早期以 120 epoch
  运行观察为欠拟合，因此固定增大轮数；两种变体使用相同轮数。

## 结构约束版本

`StructuralConstraintModule` 与主模型分离，只在对齐训练时叠加，便于保留整分子-only 消融：

1. **原子**：所有原子嵌入经投影后与对应图片/文本向量做 anchored InfoNCE；
2. **键**：每条键两端的平均原子嵌入经投影后做同样约束；
3. **官能团**：12 种 SMARTS 官能团命中的原子池化后，作为一个局部锚点对齐；
4. **Murcko 骨架**：骨架原子上平均嵌入投影后对齐；
5. 附加结构属性约束：从图片/文本嵌入预测元素占比、键类型占比、官能团存在性（25 维 BCE）；
6. 骨架类别约束：用训练集 7 个 scaffold 类做交叉熵（未知忽略）。

权重：atom/bond/functional_group/scaffold 各 0.15，attribute/scaffold_class 各 0.20，
局部对比温度 0.1。仅整分子对齐模型不创建该模块。

## 双向检索结果（500 epoch）

候选库是全部 28 个实体，查询为 val 或 test 实体；正样本是同一实体的另一模态。
单个实体只有一个正样本，故 Recall@k 等价于“正样本是否在 top k”。完整表见
`reports/multimodal_alignment.md`。

**whole_molecule_only · test**

| 方向 | R@1 | R@5 | R@10 | MRR |
| --- | ---: | ---: | ---: | ---: |
| structure → image | 0.667 | 1.000 | 1.000 | 0.833 |
| image → structure | 0.333 | 1.000 | 1.000 | 0.611 |
| structure → description | 0.000 | 0.667 | 1.000 | 0.375 |
| description → structure | 0.333 | 1.000 | 1.000 | 0.567 |
| structure → name | 0.000 | 0.667 | 0.667 | 0.256 |
| name → structure | 0.333 | 0.667 | 0.667 | 0.424 |

**with_structural_constraints · test** 所有方向 R@1 = 0，R@5 0.333–0.667，R@10 0.667–1.0，
MRR 低于 whole-only。结构约束在这个 22 训练实体的种子集上没有带来收益，
只说明消融接口可用，不能作为“约束无效”的统计结论。两种 checkpoint
（`artifacts/alignment/whole_molecule_only.pt`、`with_structural_constraints.pt`）都已保留。

## 误检样例（whole_molecule_only · test Top-1 错误）

- structure → image：Toluene → Benzene（正确项第 2）
- structure → description：Toluene → Benzene（第 8）、Aspirin → Naproxen（第 2）
- structure → name：Toluene → Benzene（第 2）、Aspirin → Naproxen（第 5）
- image → structure：Toluene → Phenol（第 3）、Aspirin → Naproxen（第 2）
- name → structure：Aspirin → Benzoic Acid（第 5）、L-Leucine → Norepinephrine（第 14）

完整逐方向 `errors` 在 `reports/multimodal_alignment.json`。

## 结论与限制

- 本阶段实现了真正的多模态对齐模型和可对比的结构约束消融；当前种子集只有 22 条训练、
  3 条 val、3 条 test，**所有数字仅用于管线验收，不能外推 generalization**。
- 名称/描述的字符 hashing 编码器是轻量基线，未用化学语言模型。
- 结构约束版的超参数未调；val 只有 3 条，无法可靠做模型选择，因此使用了固定 500 epoch。
- OCSR 对照已完成（见 `reports/ocsr_baseline.md`）；下一步需要扩大数据并用多个 seed 复验。

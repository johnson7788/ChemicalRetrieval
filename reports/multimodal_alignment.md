# multimodal-alignment-v1

seed=42 · epochs=500 · train=22 · val=3 · test=3

候选库为全部 28 个实体（含训练实体），查询仅为 val/test 实体；“正确候选”是同一实体的另一模态，不是同一向量。该报告用于小样本管线验收，不是稳定 effect-size 估计。

## 方法

- 三个编码器：预训练分子图编码器、64×64 灰度结构式 CNN、字符 n-gram hashing 文本 MLP。
- 每个模态经轻量适配器进入 96 维共享空间，再通过同一个残差 MLP 融合主干并 L2 归一化。
- 5 个跨模态对（结构-图、结构-描述、结构-名称、图-描述、图-名称）使用对称 InfoNCE + 对角二分类匹配损失。
- 约束版额外使用原子、键、官能团、Murcko 骨架的局部嵌入对比损失，以及结构属性/骨架类别辅助损失；仅整分子版保留用于消融。

## 双向检索结果

### whole_molecule_only

| 方向 | val R@1 | val R@5 | val R@10 | test R@1 | test R@5 | test R@10 | test MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| structure->image | 0.000 | 0.667 | 0.667 | 0.667 | 1.000 | 1.000 | 0.833 |
| image->structure | 0.333 | 0.667 | 0.667 | 0.333 | 1.000 | 1.000 | 0.611 |
| structure->description | 0.000 | 1.000 | 1.000 | 0.000 | 0.667 | 1.000 | 0.375 |
| description->structure | 0.333 | 1.000 | 1.000 | 0.333 | 1.000 | 1.000 | 0.567 |
| structure->name | 0.333 | 0.667 | 0.667 | 0.000 | 0.667 | 0.667 | 0.256 |
| name->structure | 0.333 | 0.667 | 0.667 | 0.333 | 0.667 | 0.667 | 0.424 |

训练末 loss：0.3626；checkpoint：`artifacts/alignment/whole_molecule_only.pt`

### with_structural_constraints

| 方向 | val R@1 | val R@5 | val R@10 | test R@1 | test R@5 | test R@10 | test MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| structure->image | 0.333 | 0.667 | 0.667 | 0.000 | 0.667 | 1.000 | 0.319 |
| image->structure | 0.000 | 0.667 | 1.000 | 0.000 | 0.667 | 1.000 | 0.315 |
| structure->description | 0.000 | 1.000 | 1.000 | 0.000 | 0.333 | 1.000 | 0.262 |
| description->structure | 0.000 | 1.000 | 1.000 | 0.000 | 0.333 | 1.000 | 0.270 |
| structure->name | 0.000 | 0.667 | 0.667 | 0.000 | 0.333 | 0.667 | 0.175 |
| name->structure | 0.333 | 0.667 | 0.667 | 0.000 | 0.333 | 1.000 | 0.181 |

训练末 loss：1.0918；checkpoint：`artifacts/alignment/with_structural_constraints.pt`

## 误检样例（test，Top-1 错误）

### whole_molecule_only

- structure->image：Toluene → Benzene（该目标排第 2）
- image->structure：Toluene → Phenol（该目标排第 3）
- image->structure：Aspirin → Naproxen（该目标排第 2）
- structure->description：Toluene → Benzene（该目标排第 8）
- structure->description：Aspirin → Naproxen（该目标排第 2）
- description->structure：Toluene → Phenol（该目标排第 5）
- description->structure：Aspirin → Naproxen（该目标排第 2）
- structure->name：Toluene → Benzene（该目标排第 2）
- structure->name：Aspirin → Naproxen（该目标排第 5）
- name->structure：Aspirin → Benzoic Acid（该目标排第 5）
- name->structure：L-Leucine → Norepinephrine（该目标排第 14）

### with_structural_constraints

- structure->image：Toluene → Aniline（该目标排第 8）
- structure->image：Aspirin → Salicylic Acid（该目标排第 3）
- image->structure：Toluene → Benzene（该目标排第 9）
- image->structure：Aspirin → Methyl Salicylate（该目标排第 3）
- structure->description：Toluene → Aniline（该目标排第 7）
- structure->description：Aspirin → Methyl Salicylate（该目标排第 7）
- description->structure：Toluene → Epinephrine（该目标排第 6）
- description->structure：Aspirin → Naproxen（该目标排第 7）
- structure->name：Toluene → Aniline（该目标排第 3）
- structure->name：Aspirin → Methyl Salicylate（该目标排第 11）
- name->structure：Toluene → Aniline（该目标排第 3）
- name->structure：Aspirin → Ketoprofen（该目标排第 9）

完整误检明细在 JSON 的每个方向 `errors` 数组。

## 结论与限制

- 500 epoch 下，仅整分子对齐版的 test `structure->image` R@1 为 0.667，`structure->description` 的 R@10 为 1.000，`structure->name` 的 R@1 为 0.000。
- 加入结构约束的版本在本种子集没有带来提升，多个方向反降（约束 loss 仍高于对齐 loss）。不能据此声称约束有效或无效；训练样本只有 22 个、val/test 各 3 个。
- 后续需要更大规模多模态数据、验证集模型选择和随机种子重复实验。

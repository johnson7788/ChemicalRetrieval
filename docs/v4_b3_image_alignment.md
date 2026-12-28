# V4 B3 结构↔图像对齐

脚本：`scripts/train_v4_image_alignment.py`、`scripts/evaluate_v4_image_styles.py`、
`scripts/analyze_v4_image_errors.py`；图像缓存：`.data_cache/v4_image64_u8.npy`（100k×64×64
uint8）。报告：`reports/v4_image_alignment_val_{frozen,finetune}.json`、
`reports/v4_image_style_eval.json`、`reports/v4_image_error_analysis.json`。

## 训练

- 结构塔 = V4 GINE+SupCon seed42；图像塔 = StructureImageEncoder(64维)。
- frozen：冻结结构塔，图像塔 20 epoch（MPS）；finetune：图像塔加载 frozen 权重后，
  结构塔+图像塔 5 epoch 联合训练，batch512，temperature .07，lr1e-3。
- 验证：`data/eval_v4/{structure_to_image,image_to_structure}_val.json`（10,000 queries，
  all-100k gallery）。

| 模型 | direction | R@1 | R@5 | R@10 | MRR@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| frozen 20ep | structure→image | .0015 | .0057 | .0107 | .0035 |
| frozen 20ep | image→structure | .0016 | .0084 | .0150 | .0046 |
| **finetune 5ep** | **structure→image** | **.1326** | .3303 | .4370 | .2179 |
| **finetune 5ep** | **image→structure** | **.1168** | .3031 | .4052 | .1969 |

frozen 5ep 时仅 .0001/.0003，20ep 仍近 zero；**解冻结构塔联合训练提升约 80 倍**。
但绝对 .117–.133 R@1 仍然低，不代表图片→结构已可用。finetune test 未评（B3 仍 val）。

## 绘图风格 / 分辨率鲁棒性（1,000 val queries，exact top1）

| 图像版本 | frozen R@1 | finetune R@1 | finetune R@5 |
| --- | ---: | ---: | ---: |
| original 160×160 | .001 | .115 | .28 |
| RDKit 重绘 160×160 | .001 | .115 | .28 |
| RDKit 重绘 128×128 | .000 | **.000** | .000 |
| RDKit 重绘 64×64 | .000 | **.000** | .000 |
| RDKit 黑白粗线 128×128 | .000 | **.000** | .000 |

128 重绘与原图的相关 .994、像素平均差 1.44，但精度从 .115 → 0：模型对图像风格/分辨率
**极敏感**，只在训练分发（160→64 resize）上工作。需要数据增强/多风格训练后才能宣称视觉鲁棒。
仓库无独立外部结构图来源（`data/sample/images` 同 RDKit 同源，不算外部）；外部图泛化**未评估**。

## 图片→结构：exact vs candidate retrieval / 错误类型

- exact top1（预测 candidate==query entity）：**.1168**；top5 exact .3030。
- 错误 8,832 条，按 RDKit 分子式、键型计数、非异构 SMILES、手性中心启发式分类：
  `substituent_or_formula_diff` 8,540；`other_connectivity` 234；`bond_type_diff` 33；
  `chirality_stereo_only` 25（有 5 例/类的 JSON 例子）。
- 这是粗粒度错误归因，不是等价于“模型只错键型/手性”；主体错误仍是结构完全不同的取代基/
  分子式差异。例子见 `reports/v4_image_error_analysis.json`。

## 结构检索退化

B3 finetune 结构塔（图像联合）使 same-scaffold val Hit@1 从 GINE+SupCon 的 **.8777
↓ 到 .6217**（Hit@5 .7922、Hit@10 .8374；`reports/v4_b3_finetune_same_scaffold_val.json`）。
即图像对齐收益以结构几何为代价，不能通过 A4 的结构保护线；B4 因此尝试 joint + scaffold
SupCon 恢复。

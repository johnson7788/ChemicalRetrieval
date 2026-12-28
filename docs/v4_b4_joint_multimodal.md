# V4 B4 三模态联合（首轮，未达 A4 标准）

脚本：`scripts/train_v4_joint_multimodal.py`；报告：
`reports/v4_joint_multimodal_val_{joint,joint_scaffold}.json`。

本轮把“共享主干”具体化为 **共享结构编码器**：结构 GINE、图像塔、名称文本塔在
同一结构塔下联合训练。三种对照：

- **独立对齐基线**：B2 的 name 塔（原始 GINE 冻结）+ B3 的 image 塔（finetune 结构）
  分别训练，不共享同一联合优化。
- **joint**：从 B3 finetuned 结构+图像塔和 B2 name 塔初始化，3 epoch 联合
  loss = InfoNCE(structure,image) + InfoNCE(structure,name)。
- **joint + scaffold SupCon**：同 joint，加 weight .5 的 same-scaffold SupCon（组平衡
  采样 128 anchor+positive 对）。仅改这一个因素。

## Validation 结果（10,000 queries）

| 状态 | structure→image | image→structure | structure→name | name→structure | same-scaffold Hit@1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| independent dual-tower baseline（B2/B3） | .1326 | .1168 | .0234 | .0414 | .8777（原 GINE+SupCon） |
| **joint before**（B3结构+B2文本） | .1326 | .1168 | .0021 | .0021 | .6217 |
| joint 3ep（无约束） | .1240 | .1127 | **.0745** | **.0846** | .6801 |
| joint 3ep + scaffold SupCon .5 | .0922 | .0831 | .0695 | .0789 | **.7421** |
| joint 3ep + scaffold SupCon 1.5 | .0570 | .0528 | .0591 | .0678 | **.7799** |
| joint 3ep + anchor-z0 λ5 | .0582 | .0588 | .0671 | .0889 | **.7542** |

- 联合训练把错位的 name 塔从 .0021 拉到 .0745/.0846（甚至高于 B2 原 .0234/.0414），
  但 image 从 .1326/.1168 降到 .1240/.1127。
- 加 SupCon 把 same-scaffold 从 .6217提升到 .7421，仍**远低于**结构保护阈值
 （GINE+SupCon .8777 − .01 = .8677），且 image/name 继续下降。
- 强调 SupCon weight 1.5 只把 same 增到 .7799，仍远低 .8677，image/name 进一步掉；
  继续加的边际已小，说明共享受损不是简单调权重即可修复。
- 锚定原 GINE+SupCon z0（λ5）只把 same 拉回 .7542（同 B3 finetune .6217 起点），
  image/name 仍低；无法通过 guard。
- **未达到 A4 标准**；未跑 test。best 对照仍是独立对齐（image .1326/.1168，name .0234/.0414
  + 原 GINE+SupCon .8777）。本轮联合未寻得 Pareto 点。

## 结论

联合会改善 name 对齐，却显著损耗结构塔的 same-scaffold 几何；scaffold SupCon
能把结构指标拉回一部分但还不够，且会压 image/name。说明 **共享结构塔的梯度冲突**
是当前瓶颈；需要共享主干/适配器隔离、分任务 LoRA、梯度投影或更强的结构约束/
多任务权重调度，才值得宣称三模态共享表征有收益。

范围限制：本轮只用了 name 文本，未包含 description、图像增强；`shared-backbone`
指共享 GINE 结构编码器，并非新的 Transformer 共享 trunk；也未做严格等多参数预算。
后续 anchor（拉向原 GINE z0）也失败 → B4 仍无法解锁 C4。

## B4 adapter 重试（线性 adapter）

冻结 GINE+SupCon z0 作结构保护头（same-scaffold .8777），在 V4 train 上 affine ridge 拟合
z0 → B3 image space / B4 joint name space，尝试保留 guard 同时恢复跨模态：

- z0→z_sft val cosine 仅 **.6378**（线性不可对齐）；
- structure→image .0014、image→structure .0022；structure→name .0121、name→structure .0180；
- 六方向 macro R@1 **.0097**，低于 frozen dual-tower baseline **.0154**。
- 结论：线性 adapter 失败；共享结构塔的非线性联合漂移不能仅靠 affine 映射修复。

## B4 adapter 重试（MLP）

把 affine 换成 residual MLP（64→256→64, 100 epoch full-batch），仍冻结 z0 作为保护头：

- best val cosine to z_sft 仅 **.692**（linear .638，略升但远未对齐）；
- structure→image **.0021**、image→structure **.0028**；
- guard .8777 未受损，但 image 对齐未恢复。
- 结论：MLP adapter 同样失败；需要真正把 adapter 放入 GINE 层内/其它训练目标，或重新考虑
  B4 目标。

## B4 LoRA 重试（GNN 层内 rank4）

- 从 V4 GINE+SupCon seed42 出发，冻结全部原参数，仅在 GNN 线性层加 LoRA（rank4，
  5,592 可训练参数），联合训练 image/name 3 epoch。
- after：same-scaffold **.7614**（仍低 .8677）、structure→image .0169 / image→structure
  .0134、structure→name .0555 / name→structure .0679。
- LoRA guard 比 from-scratch joint(.6801)高，但仍未过保护线；image 仍远低 B3 .1326。
- 结论：层内小 LoRA 也不足以解决；继续无新保证、不宜把 C4 视为已解锁。

## B4 双头 shared residual adapter 重试

冻结 z0 结构保护头（guard .8777），另训练共享 residual adapter g(z0) 直接做 image/name
InfoNCE（3 epoch；image/text tower 可训练，从 B3/B2 权重初始化）：

- guard .8777 保持；after structure→image .0052 / image→structure .0047（远低 B3 .1326/.1168）；
- name 从 .0196/.0305 升到 .0325/.0442，略超 B2 .0234/.0414，但绝对值仍低；
- 结论：保护头可保 guard，但共享 residual adapter 3epoch 只能带来很小的跨模态收益，
  仍不能通过 B4 主指标/验收。

## B4 per-modality adapter（image/name 各自 adapter，8 epoch）

- 各自 residual MLP adapter + 原 B3/B2 编码器；guard 仍用 z0（.8777）。
- after：image .0075/.0061、name .0385/.0541。较共享 adapter 略高，但仍远低
  B3 .1326/.1168 与 B4 joint name .0745/.0846；未通过。
- 结论：独立 adapter 的跨模态收益仍远不足，不能解锁 C4。

## B4 PCGrad 梯度投影重试（3 epoch）

从 B3 finetune 状态，把 `image+name InfoNCE` 与 `scaffold SupCon` 的 per-param 冲突梯度
互相投影（PCGrad；dot<0 时做 projection；每参数平均合并）：

- after：same-scaffold **.7700**、structure→image .0692 / image→structure .0639、
  structure→name .0638 / name→structure .0732。
- 相比 SupCon1.5（.7799, .057/.0528, .0591/.0678），跨模态略好但保护更低；仍未过 .8677。
- 结论：2-task PCGrad 仍未找到 Pareto 点；B4 未通过，C4 仍阻塞。

## B4 后置恢复头 h(z_sft)→z0 重试

从 B3 finetune z_sft 出发（image 用 z_sft 的 .1326/.1168 保留），训练 residual MLP
h(z_sft) 重建原 z0，用于 same-scaffold 与 name：

- 200 epoch 后 val cosine 仅 **.5964**；same-scaffold **.7246**（仍<.8677）；
  structure→name .0106 / name→structure .0136（B2 原 .0234/.0414 仍更好）。
- 结论：z_sft 到 z0 的漂移无法用后置 MLP 完全恢复；B4 仍失败，C4 阻塞。

## B4 后置 scaffold head（直接 SupCon，不回归 z0）

冻结 z_sft，训练 residual head h(z_sft) 直接做 group-balanced same-scaffold SupCon（50 epoch）：

- val same-scaffold Hit@1 最高 **.7733**（epoch49），仍未到 .8677；
- image 保留 B3 .1326/.1168；
- 相比回归到 z0（.7246）略好，但仍说明 z_sft 中的 scaffold 几何信息已损耗，后置头无法恢复。

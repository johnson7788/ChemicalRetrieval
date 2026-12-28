# V4 研究结论（2026-12-26）

## 结论

**V4 的统一化学检索目标未达到验收标准。** 在 100k、V4 多骨架隔离的验证上，
没有单一共享 checkpoint 同时满足跨模态收益与 same-scaffold 结构保护；保留专用模型是
当前唯一有证据支持的选择。

## 同条件质量与覆盖率

| 任务 | 最佳专用/对照 | 指标（V4） | 覆盖率 | 采用决定 |
| --- | --- | ---: | ---: | --- |
| same-scaffold structure | GINE+SupCon 3 seed | val .8735 / test .8815 Hit@1 | val 7,791 / test 8,019 | 保留专用结构塔 |
| same-scaffold baseline | Morgan Tanimoto | val .7034 / test .7177 | 同上 | 参考 baseline |
| image→structure | B3 finetune / frozen | val .1168 / .0016 Hit@1 | 10,000 | 不达可用；保留 RDKit/OCSR 专用 |
| structure→image | B3 finetune / frozen | val .1326 / .0015 Hit@1 | 10,000 | 同上；128重绘崩到0 |
| name aligned | B2 frozen | val .0414 name→structure / .0234 反向 | 10,000 | 太弱，不采用共享文本检索 |
| description/deid | B2 | .0138→.0023（deid） | 10,000 | 证据不足；deid 暴露标识符依赖 |
| reaction→product | reaction-specific | val .5035 / test .6224 R@1 | 5,587 / 3,570 | 保留专用反应模型 |
| molecule→property card | text tower | val .0018 R@1 | 10,000 | 采用精确 lookup，不用学习检索 |
| molecule→association | text tower | val .0016（615） | 615 | 仅弱诊断，不能采用 |

其他：B3 图像对齐后 same-scaffold 退化 .8777→.6217；B4 joint 3ep 让 name .0021→.0745/
.0846，但 same .6217→.6801；SupCon .5→.7421、1.5→.7799，仍远低于 .8677 保护线。
**未通过 A4 标准；无实测共享模型优于独立双塔。**

## 成本与限制

- 100k 图像/结构 cache 后，B1 smoke：0.50s/1024 样本（2,033 rows/s，峰值2.26GB），
  全 79,961 一 epoch 线性估计约39s；GINE masked pretrain seed42 实际约528s。
- 所有结论限制在同主机、同数据；很多方向仅 seed42；未知外部图/OCSR 没有 100k 同划分基线。
- 独立相关性（C3）缺逐测定 outcome 面板；弱 active-assay 诊断仅400 query，差异不足下结论。
- B4 的 “shared backbone” 是共享结构编码器，不是一个大 Transformer 共享 trunk；
  也未做严格等参数预算对照，不能作为通用统一架构的最终否定。

## 逐任务决定与下一步

- same-scaffold structure：**保留 GINE+SupCon 专用模型**（可作结构塔/对照）。
- image→structure：**保留 RDKit 精确/子结构索引与 OCSR 专用流程**；图像对齐仅研究。
- 文本/知识：采用精确 lookup；等独立数据、去标识文本增强后再试。
- reaction：保留 reaction-specific 模型；不直接与结构塔共享而牺牲结构检索。
- **是否扩大联合训练 / 与 ChemRxn-FM 共享参数：暂不建议。** 先解决梯度冲突
  （adapter/LoRA、梯度投影、任务调度）和独立 gold benchmark，再考虑更大预算。

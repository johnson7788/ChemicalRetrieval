# V4 验收协议（预注册）

创建于 2026-12-25，在查看 V4 test 上任何模型分数之前冻结。
对应 JSON：`reports/v4_evaluation_protocol.json`；样本：`data/eval_v4/index.json`（A3）。

## 数据与边界

- `scaffold_split_v4`: train 79,961 / val 10,000 / test 10,039；scaffold 隔离，跨集
  entity/scaffold/connectivity/union-group 交集 0。
- 开发：`scaffold_split_v4.val`，用于选模与调参。
- 最终：`scaffold_split_v4.test`，冻结后一次性评估；不得回传调参。
- 所有模型必须从 V4 train 从随机初始化训练；旧 checkpoint 已被隔离，不能用于初始化。
- 所有方向使用 `data/eval_v4/candidate_library.json` 的 all-100k 候选。same-scaffold
  排除 query 自身；跨模态候选保留同实体目标。

## 主指标与对照

- **主指标**：六个跨模态方向的 **宏平均 R@1**（等权平均
  `structure_to_name/name_to_structure/structure_to_description/description_to_structure/structure_to_image/image_to_structure`）。
  同时逐方向报告 R@1/R@5/R@10/MRR，不得只报宏平均。
- **主要对照**：同数据、同候选、同参数量预算的 **独立双塔**（每个模态单独 encoder，不做
  共享结构编码器）；另报各自专用模型基线。
- 附加对照：Morgan 指纹（同骨架结构检索）、V4 from-scratch GINE+SupCon、反应专用模型
  （C1）；图片→结构另报 OCSR。
- 比较只在同方向、同有效查询、同候选库上做 paired per-query 比较。

## 通过门槛（全部满足）

1. 3 个 seed（42/43/44）的 per-query 差先取 seed 平均；宏平均 R@1 的
   `unified − dual_tower` > 0。
2. 对同一 query 配对的 bootstrap（1,000 次，seed 20261224）95% CI 下界 > 0。
3. 每个 seed 的 `unified − dual_tower` 宏平均 R@1 方向一致（均 > 0）。
4. **结构保护**：V4 上 same-scaffold `structure_to_structure_scaffold` 的 Hit@1
   不得比 from-scratch GINE+SupCon 基线低超过 **1.0 百分点**（绝对差 `≥ −0.01`）。
5. 六方向中任一方向相对 dual tower 的 R@1 退化不得超过 2.0 百分点；超过必须列出失败原因。

未达到即写“证据不足/未通过”，不继续扩大训练；允许上报负结果。

## 置信区间与多重比较

- 主要 CI：对每 query 的配对差，按方向内重采样 query 1,000 次（seed 20261224），
  再对 6 方向宏平均；同一 bootstrap 索引同时用于模型。
- 3 seeds 的均值与样本 SD 必报，每个 seed 单独报。
- 六个方向的逐方向 CI 属于次要、描述性；不因仅一个方向显著而宣称主指标通过。

## 选模与停训规则

- 只用 V4 val 选 checkpoint/超参；默认配置固定（预训练 20 epochs、SupCon 5 epochs、
  batch 512、lr 见脚本），不因 test 改。
- 不使用 test 做 early stopping、阈值/权重/超参选择或分类阈值搜索。
- 汇总时同时记录有效查询数与覆盖率；缺模态 query 不得静默丢弃。

## 算力预算

- seed 42/43/44 三个独立训练；每 seed 结构预训练 ≤20 epochs，监督对比 ≤5 epochs，
  评测按 chunk 进行（不得存全量 100k×100k 相似度矩阵）。
- 本轮基线预算上限：≤60 CPU 分钟/seed、≤6 小时总计算；超出记未完成，不降低门槛。
- 同一 budget 下比较独立双塔与统一模型。

## 预注册后的当前进度（3 seeds）

- **Morgan 指纹**：same-scaffold val Hit@1 **.7034**、test **.7177**（7,791 / 8,019 valid）。
- **V4 GINE masked pretrain**（3 seeds，20 epochs，from scratch）：val Hit@1 mean .4838 ± .0102。
- **V4 GINE+SupCon**（3 seeds，5 epochs）：val Hit@1 **.8735 ± .0062**
  （42 .8777 / 43 .8764 / 44 .8664）；test Hit@1 **.8815 ± .0052**
  （42 .8875 / 43 .8778 / 44 .8793），test Hit@5 .9604、Hit@10 .9739、MRR .9155。
- test 是在协议冻结后才评的，仅作为 baseline，未用于选模。
- 还缺：独立双塔、reaction-specific baseline、OCSR；因此 A4 尚未完成。

# V4 C1 加入反应匹配

脚本：`scripts/train_v4_reaction_baseline.py`、`scripts/analyze_v4_c1_reaction_impact.py`；
报告：`reports/v4_reaction_baseline.json`、`reports/v4_c1_reaction_impact.json`。

从 **B4 的最佳对照结构塔**（V4 GINE+SupCon seed42）初始化，在隔离 V4 ORD split 上训练
reaction-context→product 检索（每产物最高收率代表一条；`ReactionMatchingModel`，
200 epoch，gallery 2,121 个全库产物）。

- 训练实际：50,037 条 train 反应 → **1,317 代表反应/1,317 唯一产物**。
- 与 100k 分子库重叠：4,350 个 ORD 唯一分子中 **518 (11.91%)** 在 100k；
  50,037 train 反应中 **21,823 (43.61%)** 触及 100k 实体。
- 反应检索：val R@1 **.5035** / R@5 .7079 / R@10 .7614 / MRR .5984（n=5,587，
  gallery2,121，chance .000471）；test R@1 **.6224** / R@5 .8801 / R@10 .8913 / MRR .7397。
- **对原任务影响**：reaction 训练后的分子图编码器，在 V4 val same-scaffold
  Hit@1 从 **.8777 → .7230**（Hit@5 .8569 / Hit@10 .8951 / MRR .7808；n=7,791）。
  说明直接共用一个结构塔会损伤原结构检索；需要 adapter/分任务保护。

边界：这是用隔离 ORD 的专用 reaction 任务，不是 B4 失败的 joint 三模态模型继续联合；
主结构保护指标未通过，不宣称统一模型胜利。

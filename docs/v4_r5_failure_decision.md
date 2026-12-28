# V4 R5 失败分支收尾

- R4 seed42 筛查未过 → **不启动 C4 / 大规模五任务训练**，无 single-weight checkpoint。
- 保留专用对照：GINE+SupCon 结构相似度 .877679；OCSR DECIMER 子集 exact .904；B3 图像 .1326/.1168（弱）；C1 反应 .5035；C2 知识 .0016（弱）。
- 最大退化：结构 guard −.063879（.877679→.8138）；跨模态最大方向 name→structure −.0076。
- 后续数据需求：真正可保结构的共享方案、分辨率一致图像、可靠知识/反应监督、最终外部留出；test 已看过，不能用于再选型。
- 结论：V4 否定结论收尾，不进入 C4。
- 机器报告：`reports/v4_r5_failure_decision.json`。

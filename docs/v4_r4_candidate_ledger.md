# V4 R4 seed42 候选台账

报告：`reports/v4_r4_candidate_ledger.json`；脚本 `scripts/v4_r4_candidate_ledger.py`。

阈值：guard Hit@1 ≥ .867679（seed42 GINE+SupCon .877679 减 .01）；同时必须有 R1 六主方向完整结果。

| candidate | guard | 主方向数 | 判定 |
| --- | ---: | ---: | --- |
| joint | .6801 | 4 | fail_guard |
| joint_scaffold | .7421 | 4 | fail_guard |
| joint_scaffold_w15 | .7799 | 4 | fail_guard |
| joint_anchor5 | .7542 | 4 | fail_guard |
| b4_lora | .7614 | 4 | fail_guard |
| b4_pcgrad | .7700 | 4 | fail_guard |
| b4_dual_head_adapter | .8777* | 4 | 证据不足（缺主方向） |
| b4_per_modality_adapter | .8777* | 4 | 证据不足（缺主方向） |
| b4_recovery_head | .7246 | 2 | fail_guard |
| b4_scaffold_head | .7727 | 0 | fail_guard |
| b4_adapter_experiment | .8777* | 4 | 缺 deid 方向，旧 raw 描述不算主方向 |
| b4_adapter_mlp | .8777* | 0 | 证据不足 |
| r2_shared_full_seed42 | .8138 | 6 | fail_guard；预算未匹配 |

*为报告中沿用/按构造写入的 guard 常量，未重新实测，不能当 measured evidence。

结论：**没有任何候选同时满足 guard 与六主方向**。R4 的 seed42 screen 失败结论不变。

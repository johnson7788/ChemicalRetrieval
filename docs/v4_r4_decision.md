# V4 R4 决策：seed42 筛查失败，未进入三 seed 正式复验

报告：`reports/v4_r4_decision.json`；脚本 `scripts/v4_r4_decision.py`。

- 候选：`r2_shared_full_seed42_exploratory`（R2 全量探索）
- seed42 GINE+SupCon guard 基线：**.877679**，允许下限 **.867679**
- 候选 guard：**.8138**，绝对变化 **−.063879** → **失败**
- macro：候选 .019283 vs independent .021900，差 **−.002617** → **失败**
- 六个方向无单方向掉超 .02：最大 −.0076（name→structure）→ 该条通过（描述性）
- **budget_matched=false** → 作为正式对照属于 **证据不足**
- **seed42 筛查未过 → 按 R4 规则不补跑 seeds43/44**
- mean/SD：null（仅 seed42）；正式三 seed bootstrap：未运行
- 描述性 seed42 配对 bootstrap（1,000 次，seed20261224；非正式）：
  - query 级 95% CI [−.003700, −.001500]
  - scaffold 整组 95% CI [−.003973, −.001437]

**结论：没有候选通过 seed42 筛查。** 按清单走 R5 失败分支：保留最佳专用对照，不启动大规模五任务训练。

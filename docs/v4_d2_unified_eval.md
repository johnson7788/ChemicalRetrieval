# V4 D2 统一评测（对冻结 GINE+SupCon 基线；D2 仍未勾选）

脚本：`scripts/v4_d2_unified_eval.py`；报告：`reports/v4_d2_unified_eval.json`；
逐查询数组：`artifacts/v4_d2_per_query_test.npz`。

本轮只对**唯一通过验证的冻结结构基线 GINE+SupCon 3 seeds**做了完整 test 逐查询评测。
没有通过的“统一多模态模型”，因此六方向 unified 主指标尚不能做；D2 不勾选。

- test: scaffold_split_v4.test valid 8,019 queries，926 个 scaffold groups。
- **tie-aware（主）**：Hit@1 mean **.881781 ± .005095**（42 .887642 / 43 .878414 / 44 .879287）；
  Morgan .723033；paired diff .158748，query bootstrap 95% CI **[.149977,.167561]**，
  scaffold-cluster bootstrap CI **[.136816,.183706]**（1,000 resamples, seed20261224）。
- argmax-first tie-break：GINE .881573 ± .005193；Morgan .716798；diff .164775，
  query CI [.155963,.173797]、cluster CI [.143316,.190198]。
- **并列**：8,019 条查询中 664 条有 top1 tied（8.3%）；因此之前的 Morgan .7177/seed43 .87779
  与 argmax-first .716798/.877915 有小幅差异，tie-aware 是更稳妥的主口径。
- 逐查询保存：seed_hit1、tie_seed_hit1、morgan_hit1、tie_mean_seed_hit1、top1_seed等。

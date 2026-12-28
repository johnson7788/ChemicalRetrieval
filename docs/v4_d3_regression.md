# V4 D3 回归与复验

脚本：`scripts/v4_d3_regression_checks.py`；报告：`reports/v4_d3_regression_report.json`。

- manifest：9 directions，0 errors；candidate file sha 与 candidate_ids sha 均匹配；
  positives 都在候选库、valid_count 一致、无空 positives；cross-modal 保留同实体目标，
  same-scaffold 排除自身。
- data leakage：entity 三对交集 0、union-group 三对交集 0、存储 checks 全0。
- 并列：7,791 条 GINE val 查询中 top1 并列 17 条、top10 边界并列 12 条；
  17 条并列中 8 条有正例，按当前 tie 顺序选中正例 8/8（不影响 observed hit1）。并列的任意
  顺序可能影响其它 query；已记录，需要在最终评测采用 tie-aware 规则。
- 指标重算：GINE+SupCon seed42 val Hit@1 = **.877679**，与报告一致。
- reload 一致性：B1 smoke resume loss diff 0.0、checkpoint reload embedding diff 0.0。
- 权重 hash 抽查：GINE+SupCon seed42、B4 joint seed42 均与 artifact_hashes 一致。
- RDKit 引擎回归（test_engine/test_benchmark/test_normalize/test_indexes）exit code 0。
- fresh process（`python -I`）独立重读磁盘、重算：Hit@1 .877679，4.29s/7,791 查询
  （1,817 q/s），无差异。
- 限制：只做了同主机/同 interpreter 的 fresh-process 抽查，**未做跨机器独立环境**；
  未复现差异。`independent_environment` 字段已注明。

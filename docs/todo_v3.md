# ChemRetrieval-FM｜todo_v3：100k 结构检索诊断与门槛

依据：GPT 对 100k GINE 负结果的四步建议（2026-12-25）。
**目标**：先确认 `scale_graph_pretrain` 对比公平并复验，再尝试有监督/对比学习 GINE；
只有达到预先定义的验证门槛才启动 100k 多模态联合训练。

> **V3 完成度：5 / 6（83.3%）** · 更新于 2026-12-25

## 1. 先复核 100k 实验协议（不重训）

- [x] 复核 split/候选库/eligible 查询、两种相关性、同 seed 数据、GINE vs Morgan 同查询集合；
  检查重复/盐型/立体化学/近重复结构跨切分，产出协议审计。（`docs/scale_graph_protocol_audit.md`；发现 scaffold val 全为苯环、6 个电荷态跨 split、375 个 ≥.9 近邻）
- [x] 给出 GINE 相对 Morgan 的逐查询配对差值和 bootstrap CI（非只报 GINE 三 seed 波动）。（`reports/scale_graph_protocol_audit.json`；20ep 掩码 GINE 配对差均为负）

## 2. 有针对性的结构检索诊断

- [x] 在相同训练数据和候选库上比较 Morgan、当前 GINE、未预训练 GINE、有监督/对比学习 GINE。（`reports/scale_gine_controls.json`：untrained .700/.595、pretrain .685/.561、random-init SupCon .911/.854、pretrain+SupCon .929/.885；`docs/scale_gine_supervised.md`）
- [x] 分离相关性定义（scaffold / Tanimoto 阈值等），按骨架/大小/手性/取代基分组做误差分析。（same-scaffold: GINE .9295/.8849 胜；Tanimoto≥.7: Morgan .508/.502 胜 GINE .316/.315；分组见 `reports/scale_gine_error_analysis.json`）

## 3. 设继续投入门槛（验证集选，测试集冻结后用）

- [x] 定义并记录验证门槛：scaffold-held-out 主指标超过 Morgan、跨 seed 稳定、配对 CI 支持正向差异；
  不靠 entity-level 提升掩盖 scaffold 退步。（`reports/scale_gine_super_gate.json` frozen before test；test scaffold Hit@1 .8849 vs Morgan .7250，3 seeds 均过线，paired CI [+.1519,+.1681] → gate pass）

## 4. 达标后再做 100k 多模态联合训练

- [ ] 仅在第 3 步达标后，按阶段接入图—文本/图片、反应、知识任务（否则记录未通过，不启动）。
  （gate 已通过，但 100k 多模态全任务训练本轮尚未启动）

## 进度记录

- 2026-12-25：协议审计完成，发现 scaffold val 退化、6 个电荷态跨 split、近重复问题；
  same-scaffold 监督对比 GINE 在冻结 test 上超过 Morgan（entity .9295 vs .7972；
  scaffold .8849 vs .7250，3 seed 稳定，paired CI 正），**V3 5/6（83.3%）**。
  但 Tanimoto-threshold 相关性上仍低于 Morgan；未启动 100k 多模态联合训练。
- 2026-12-25 继续研究 Tanimoto 阈值：MSE 蒸馏（w=.5/5/20）、score fusion（α 网格）、
  threshold InfoNCE 三组尝试在 entity val 均未成功（same-scaffold .923 附近，
  Tanimoto≥.7 hit1 .328–.332，仍远低于 Morgan .511）；记录在
  [docs/scale_gine_tanimoto_attempts.md](./scale_gine_tanimoto_attempts.md)。
- 2026-12-25 再试 neighbor-aware hardpos、bit prediction、修复后的 RRF、阈值约束 rerank：
  纯 GINE 仍没同时胜两定义（hardpos tani .371 / same .814）；**阈值约束 hybrid rerank**
  entity test same .8991 vs .7971、Tanimoto≥.7 .5078 持平（paired same CI +.095..+.109）。
  学习式 pairwise logistic 重排同样只能 trade off（same .9029/.2335、union .8948/.4805）。

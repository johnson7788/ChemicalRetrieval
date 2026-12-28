# ChemRetrieval-FM｜V5：关系蒸馏与公平验证

> 2026-12-26 · **V5 3/4（V5-1 失败后 stop branch）**。V5-2 因门槛未过不启动，C4 未勾。
> 入口：V4 结论 `reports/v4_r5_failure_decision.json`、候选台账 `reports/v4_r4_candidate_ledger.json`。

## 为什么开启 V5

- V4 的联合/约束/适配器路线都未能同时保住 same-scaffold guard 与跨模态收益；
  R4 seed42 筛查失败，按失败分支不启动 C4。
- 已知失败：权重式全局锚定/正则不能保住 scaffold 几何；冻结 z0 后从零对齐的
  adapter 又太弱；R2 对照预算未匹配，探索结果不作结论。
- 新假设：**保留 z0 的邻域关系**比强制单个向量靠近 z0 更合理。用冻结 GINE+SupCon
  在 train 上的 top-k 邻居分布做关系蒸馏，允许跨模态所需的角度变化，同时保护
  same-scaffold 排序。先验证它能否让 seed42 过 R4 筛查。

## 任务

- [x] **V5-0 外部留出与使用约束（先做）。** 另取未参与 V4 训练/验证/测试选择的外部样本，
  与 V4 test 的 scaffold 去重，固定查询/候选与来源 hash；此前看过的 test 只作历史记录，
  不得用于 V5 选型。无外部样本则 V5 只能作开发验证，禁止宣称最终确认。
  输出 `reports/v5_external_holdout.json` / `docs/v5_external_holdout.md`。
  — 完成：PubChem 随机 CID 6000 → 过滤后 **1,752** 外部实体（全 V4 scaffold/InChIKey 去重）；
    结构级、无外部图片/描述；同骨架 guard 仅141 valid、GINE external hit1 0；不可当最终确认。
    `docs/v5_external_holdout.md`。
- [x] **V5-1 关系蒸馏 seed42 假设。** 从 V4 结构基线初始化；对同一 V4 train minibatch，
  冻结 z0 的 top-k 邻居相似度分布作为 teacher，加蒸馏损失（先固定 k=20、温度按 z0
  cosine 缩放；登记权重扫描预算）；对照为同结构训练不加关系蒸馏。用 R1 六主方向
  与 guard 实测，seed42 筛查阈值 .867679；不得用 scaffold ID 作为输入。
  记录 Loss 各分量、guard、六方向、逐查询。输出 `reports/v5_r1_distill_seed42.json`。
- [ ] **V5-2 公平预算与多 seed（仅 V5-1 过筛后）。** 同源初始化、同数据/步数/选模、
  总参数与可训练参数匹配（独立双塔 vs 共享主干），补跑 42/43/44 与
  查询/骨架簇 bootstrap（各1,000，seed20261224）；记录权重 hash、峰值内存。
  输出 `reports/v5_r2_paired_val.json`。预算不匹配只记探索。
- [x] **V5-3 决策与停止。** 通过全部 R4 门槛才允许进入 C4 小规模试探；否则保留
  GINE+SupCon 结构基线/OCSR 等专用对照并停止。不得重启大规模五任务训练。
  输出 `reports/v5_r3_decision.json`。

## 明确不做

- 不继续加深原子 mean 后置头，不重复线性/MLP adapter、anchor、PCGrad 扫描；
- 不把预算未匹配的 R2 结果当公平胜负，不用已看过的测试集调参；
- 未过 seed42 筛查前不跑 43/44、不启动 C4。

- 2026-12-26：V5-1 三权重扫描完成但失败（guard .7443/.7660 < .867679，macro下降）；V5-2 不启动；V5 3/4 (stop branch)。

- 2026-12-26：V5-1b 权重插值探针：α=.1 guard .8738 过线但 image .0003/macro .0114（α0 .0116）；α0.1 联合 fine-tune 也败（guard .7428/.8049）。`reports/v5_merge_weights_decision.json`。

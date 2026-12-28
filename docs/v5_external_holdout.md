# V5-0 外部留出（PubChem 新 CID，结构级）

报告：`reports/v5_external_holdout.json`；脚本 `scripts/v5_build_external_holdout.py`。

- 来源：PubChem PUG REST `ConnectivitySMILES,InChIKey,Title`；抽样 seed 20261226，
  CID 区间 200000–499999，采样 6,000 个；fetch 重试后 retrieved 6,000。
- 过滤：invalid 1、duplicate 1、V4 connectivity 79、V4 scaffold 2,619（以及把空
  scaffold 归到 `__ACYCLIC__` 后剔除 248）→ **1,752 条外部实体**。
- 与 V4 **全部** split 的 InChIKey、connectivity block、Bemis-Murcko scaffold 去重
  （比只排 test 更强）；`scaffold_disjoint_v4=true`。
- 文件：`data/v5_external/entities.jsonl`；entity hash
  `d8e772e5886b0ad7aa26a880f75368171d5300cc988ea7fe7e99b3b323f8efaf`；query/candidate
  sha `ac8496a28622432bcf0aa048019593deccb020fe0096641fab65b400751ba647`。
- 限制：**结构级外部集**，没有外部图片/描述；1,671 个 scaffold，但 scaffold 重复只有
  60 组，valid same-scaffold guard query **141/1,752 (8.05%)**。GINE+SupCon seed42
  外部 guard Hit@1 **0.0000**（chance .000571）——外部泛化极弱，不能当最终确认。
- 使用约束：V4 test 已看过，只作历史记录；外部集不用于 V5 超参选择；只有候选通过
  V5-1/V5-2 的 seed42/R4 门槛后才做最终外部确认。无外部 cross-modal task。

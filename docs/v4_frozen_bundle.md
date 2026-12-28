# V4 D1 冻结基线包

脚本：`scripts/build_v4_frozen_bundle.py`；文件：`reports/v4_frozen_bundle.json`。

- 状态：**记录可报告的最佳冻结基线**，不是通过 A4 的统一多模态模型。
- 数据：`data/pubchem_100k/splits_v4.json`（scaffold_split_v4 主协议；`entity_split` 从旧版
  原样保留，仅实体级对照）、`data/eval_v4/index.json`、candidate_library；全部记录 sha256。
- seeds：42/43/44；权重 3 个 `artifacts/v4_gine_super/v4_scaffold_pretrained_seed*_e5.pt` 的
  sha256/bytes；另外记录 image finetune、name text、reaction baseline 权重 hash。
- 环境：Python 3.12.12、torch 2.16.0、macOS arm64、MPS available。
- 选择：验证集选出的唯一可信结构模型是 GINE+SupCon 3 seeds；没有共享模型通过。
- 示例来源：`reports/v4_image_error_analysis.json`、`reports/v4_d2_unified_eval.json`、
  `artifacts/v4_d2_per_query_test.npz`、`data/eval_v4/index.json`。
- 完整 hash 清单仍为 `reports/artifact_hashes.json`。

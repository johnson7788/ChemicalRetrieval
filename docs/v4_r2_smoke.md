# V4 R2 seed42 小样本冒烟（探索，不是公平结论）

仅验证 shared/independent 两组的训练与评测管线能否跑通，**不是** R2 的正式 V4 train 验证。

- 数据：V4 train 中 seed42 抽 2,048 条；batch 512，正好 4 步，1 pass；不选模。
- shared：1 个 GINE+SupCon → 同时接 image / name / description_deid 三塔。
- independent：3 个同源 GINE（同 state_dict 初始化）分别接对应模态塔。
- 去标识描述用同文组多正例损失（同文组不当假负例）；其他用 diagonal InfoNCE。
- 预算：shared 189,778 / independent 274,806，差 85,028（2×GINE）→ 未匹配，仅探索。

| direction | shared | independent |
| --- | ---: | ---: |
| structure_to_image | .0018 | .0018 |
| image_to_structure | .0018 | .0022 |
| structure_to_name | .0260 | .0268 |
| name_to_structure | .0382 | .0382 |
| structure_to_description_deid | .0026 | .0024 |
| description_deid_to_structure | .0029 | .0026 |
| macro R@1（Hit@1 均值） | **.0122** | **.0123** |
| guard（same-scaffold Hit@1） | **.8749** | **.8746**（三塔均值） |

4 步训练后，六方向宏平均仍很低（.0122/.0123），没有可解释的差异；**不能**据此判断
共享是否有利。guard 接近初始 .8777，说明结构塔没有被早期训练破坏。

重要修复：同骨架 guard 必须排除 self（`_eval_rank` 不排除 self，直接用它会产生 .0015
的错误值）。安全重算脚本：`scripts/v4_r2_recheck_guard.py`。

输出：`reports/v4_r2_smoke_seed42.json`、`artifacts/v4_r2_smoke/*.pt`；正式报告仍待
`reports/v4_r2_paired_val.json`。预算未匹配前，即使完成 full train，也只能记探索结果。

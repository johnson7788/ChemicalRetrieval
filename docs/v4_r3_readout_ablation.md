# V4 R3 局部读出假设与分辨率复核

完整机器报告：`reports/v4_r3_readout_ablation.json`。

## 原子读出消融（冻结 GINE，64维，相同 64→64 投影 / InfoNCE / 3 epoch）

| readout | name s→n / n→s | deid s→d / d→s | guard |
| --- | ---: | ---: | ---: |
| mol_embedding（原） | .0307 / .0363 | .0028 / .0014 | .8777 |
| atom_mean | .0065 / .0109 | .0014 / .0010 | .7652 |

- `atom_mean` 是原子隐状态 mean-pool；与 mol_embedding cosine 仅 -.0196。
- 结论：**局部原子读出无收益，反而明显更差**。按清单要求停止这条路线，不再加深后置头。

## 图像分辨率配对诊断（1000 val 子集，seed 20261225，B3 finetune）

| 版本 | Hit@1 | Hit@5 | median rank | cos to original emb | mean abs pixel diff |
| --- | ---: | ---: | ---: | ---: | ---: |
| original 160 | .115 | .28 | 20 | 1.000 | 0 |
| RDKit 160 | .115 | .28 | 20 | 1.000 | 0 |
| RDKit 128 | **.000** | .000 | 7933 | **.3857** | 2.3112 |

复现了 128 分辨率异常（预处理：L→resize64→uint8→/255-.5/.5）。

## 多分辨率增强对照（z_sft 冻结，图像塔同源 B3 finetune，5 epoch 同步数）

| 训练 | 原图 Hit@1 | 128重绘 Hit@1 | median rank(128) |
| --- | ---: | ---: | ---: |
| control 原图 | .090（基线 .115） | .000 | 9302 |
| 50%原图+50%128重绘 | .059 | .054 | 45.5 |

增强把 128 拉到 .054，但原图从 .090 跌到 .059；是明显 tradeoff，不能宣称解决。

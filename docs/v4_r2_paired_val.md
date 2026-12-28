# V4 R2 全量 V4-train 探索性对照（seed42，预算未匹配）

- 状态：`full_v4train_seed42_unmatched_budget_exploratory`。**不是公平胜负，R2 未勾。**
- 数据：V4 train 79,961 条，batch512，1 epoch = 157 步，同 batch 顺序；无选模。
- shared：1 个 GINE + 三模态塔；independent：3 份同源 GINE 各配一塔。
- deid 用同文多正例损失；其他用 diagonal InfoNCE。
- 训练 169.5s，新进程评估 159.2s，eval 峰值 RSS 4.39GB。
- 权重：`artifacts/v4_r2/shared_full.pt`、`independent_full.pt`（sha256 在 report）；
  逐查询：`artifacts/v4_r2/paired_val_per_query.npz`（16 个数组，每方向 shared/independent
  Hit@1 + guard 1 shared + 3 independent）。
- 评测采用候选 entity_id 升序的稳定 argmax；guard 已排除 self。

| direction | shared Hit@1 | independent Hit@1 |
| --- | ---: | ---: |
| structure_to_image | .00860 | .01250 |
| image_to_structure | .00560 | .00910 |
| structure_to_name | .04220 | .04190 |
| name_to_structure | .05140 | .05900 |
| structure_to_description_deid | .00260 | .00370 |
| description_deid_to_structure | .00530 | .00520 |
| **macro** | **.019283** | **.021900** |
| guard | **.8138** | **.8082（三塔均值）** |

macro diff shared−independent = **−.002617**。guard 独立三塔 .7919/.8365/.7960。
**预算未匹配**：独立 274,806 vs shared 189,778，差85,028（2×GINE）。因此不能据此
判断共享有害；仅记录探索结果。要完成 R2，先要做参数匹配（如给共享组等额有原则容量）
或同等缩减。预算匹配前不得用于 R4/判定。

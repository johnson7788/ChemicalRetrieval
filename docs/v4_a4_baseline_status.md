# V4 A4 基线状态（2026-12-25）

协议：`docs/v4_evaluation_protocol.md` / `reports/v4_evaluation_protocol.json`。

| baseline | val | test | 备注 |
| --- | ---: | ---: | --- |
| Morgan same-scaffold | .7034 | .7177 | `v4_morgan_structure_baseline.json` |
| GINE+SupCon（3 seeds） | .8735 ± .0062 | .8815 ± .0052（tie-aware .8818） | from-scratch V4 |
| 文本双塔（冻结 GINE，B2 name） | s→name .0234 / name→s .0414 | — | description .0108/.0138，deid .0012/.0023 |
| 图像双塔（冻结 GINE，B3 frozen20） | .0015 / .0016 | — | B3 finetune 非独立：.1326/.1168 |
| reaction-specific（V4 split，200ep） | .50349 | .62241 | val n=5587、gallery2121、chance .000471；train 50037 反应→1317 代表（每产物一条） |
| OCSR DECIMER-V2（1000 val 子集） | 见下 | — | coverage .10 |

- 反应脚本：`scripts/train_v4_reaction_baseline.py`；报告：`reports/v4_reaction_baseline.json`。
  20ep 时 val .1079/test .1342 → 20ep 续训至总200ep：.5035/.6224。
  Val R@5 .7079 / R@10 .7614 / MRR .5984；test R@5 .8801 / R@10 .8913 / MRR .7397。
## OCSR（DECIMER-V2，V4 val 1000 张确定性抽样，coverage 10%）

- valid SMILES **.999**；exact canonical match **.904**；exact lookup top1 **.904**；
  Morgan 检索 top1 **.964**、top5 **.989**；mean Tanimoto to truth **.974849**；
  failure count 36。`reports/v4_ocsr_baseline.json`、
  `data/eval_v4/ocsr_decimer_val_predictions.json`。
- 说明：只跑了 10% val 子集（1000/10000），非全 split 指标；它是专用 OCSR 对照，
  高于 B3 image→structure .1168，说明图片→结构仍应用专用 OCSR。

## A4 状态

四项基线现在都有：Morgan、GINE+SupCon、独立双塔（B2 文本塔/B3 冻结图像塔）、
reaction-specific；OCSR 子集另报。**A4 完成**（但无统一模型通过 A4 门槛；head-to-head 仅
作 baseline 记录，不宣称 unified 获胜）。tie-aware test GINE .8818 / Morgan .7230。

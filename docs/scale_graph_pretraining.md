# 100k 规模 GINE 掩码预训练（额外 100k 验证）

脚本 `scripts/train_scale_graph.py`；报告 `reports/scale_graph_pretrain.json/md`；
checkpoint `artifacts/scale_graph/{scope}_seed{42,43,44}.pt`（180KB each）。

## 协议

- 数据：`data/pubchem_100k`，分别用 entity_split.train 80,000 或
  scaffold_split.train 74,577 个图；**每 scope 只用其 train 图做预训练**，不触碰 test。
- GINE 从零训练：15% 原子/键掩码重建 + dropout 双视图 InfoNCE，20 epoch，batch 512，
  lr 1e-3，seed 42/43/44，CPU；100k 图 featurize 32.4 秒。
- 训练后只做 embedding（不微调），用全部 100k 图作 gallery、same-scaffold 为相关性，
  在与 `reports/scale_fingerprint_baseline.json` **相同的 eligible 查询**上计算 Hit@k / MRR@10；
  bootstrap 95% CI 为每 seed 1000-resample seed 20261224。

## 结果（test，seed 均值 ± std）

| scope | 方法 | Hit@1 | Hit@5 | Hit@10 | MRR@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| entity-level | GINE 20ep | **.685 ± .006** | .784 ± .006 | .816 ± .005 | .728 ± .006 |
| entity-level | Morgan 指纹 | **.797** | .932 | .953 | .856 |
| scaffold-level | GINE 20ep | **.561 ± .010** | .707 ± .009 | .756 ± .009 | .622 ± .010 |
| scaffold-level | Morgan 指纹 | **.725** | .915 | .946 | .806 |

- 三个 seed 的 Hit@1 CI union：entity .667–.699，scaffold .535–.580；全部低于指纹基线。
- entity seed42/43/44 Hit@1=.677/.689/.690；scaffold=.546/.569/.567。
- 20 epoch 比 1 epoch smoke（entity seed42 .716 Hit@1，未入主报告）反而下降；
  这里没有做 epoch/超参的 val 选择，只是固定 20 epoch 的预注册式报告，因此是探索性负结果。
- **结论：100k 规模掩码预训练没有超过 Morgan/Tanimoto 指纹基线**。它作为无监督图表示
  仍然有信号（Hit@1 .56–.69），但不能声称“图预训练在规模上获得收益”。
- 限制：只做了 mask pretraining、未做有监督相似/多模态微调；没有用小规模 val 选 epoch；
  same-scaffold 正例极度不平衡（见 scale fingerprint baseline）。
- 后续进展：same-scaffold 监督对比（5 epoch from pretrain）已在冻结 test 上超过 Morgan。
  这不是本轮 mask pretraining 的正面结果；见 [scale_gine_supervised.md](scale_gine_supervised.md)。

## 复现

```bash
.venv/bin/python scripts/train_scale_graph.py --epochs 20 \
  --seeds 42,43,44 --scopes entity_level,scaffold_level
```

注：在宿主 load 高、swap 满（load 21–39）时 100k featurize 曾卡住数小时；
load 回落到 3–6 后正常完成（32 秒）。若再测请确认内存/负载。

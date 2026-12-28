# ChemRetrieval-FM：单一 checkpoint 的统一模型（P1）

实现：`src/chemretrieval/training/unified.py`；训练：`scripts/train_chemretrieval_fm.py`；
checkpoint-only 评测：`scripts/evaluate_chemretrieval_fm.py`；
报告：`reports/chemretrieval_fm.{json,md}`、
`reports/chemretrieval_fm_checkpoint_eval.json`。

## 统一结构

`ChemRetrievalFM` 继承 96 维共享空间的多模态 backbone，并加入任务头/反应编码器：

```
structure graph -> MolecularGraphEncoder ┐
image ----------> StructureImageEncoder ┴→ adapters → shared trunk → 96-d z
text -----------> TextEncoder ───────────┘                         ↓
                                                ┌──── similarity ranking (same-scaffold SupCon)
                                                ├──── attribute head (25-d local structure)
image/text/knowledge ── shared trunk ───────────┼──── cross-modal InfoNCE
reaction (reactants z ⊕ conditions) ────────────┴──── reaction context encoder -> product z
```

- 所有模态共享 `adapters` 后进入同一个 `shared_trunk`，输出 96 维 L2 归一化向量；
  `chemretrieval_fm/*.pt` 单个文件包含结构/图像/文本/适配器/共享主干/属性头/反应编码器
  的全部 `state_dict`（282,731 参数）。
- **一个训练器**的 `unified_loss`：跨模态检索（5 对 InfoNCE + 匹配 BCE）、
  同骨架监督对比相似排序、局部 25 维结构属性 BCE、分子–知识卡 InfoNCE、
  反应物+条件→产物 InfoNCE + 匹配 BCE。
- 损失权重：cross 1.0、matching 0.5、similarity 0.3、attribute 0.5、knowledge 0.5、
  reaction 0.3；均在同一次 backward/optimizer step 中训练。
- `load_unified_checkpoint` 读取**一个** checkpoint 即重建完整模型；
  `scripts/evaluate_chemretrieval_fm.py` 仅从 checkpoint 加载并评估五类任务，
  与训练器内存中的 seed42 eval 结果逐字段一致，证明不是靠多个独立 checkpoint 拼接。

## 评测协议

- `entity_level`：用 entity_split.train 22 实体训练，entity_split.test 3 个评估；
- `scaffold_level`：用 scaffold_split.train 19 实体 + 对应 scaffold_holdout 图预训练训练；
  scaffold_split.test 4 个 xanthine（未见骨架）评估；
- 每协议 3 seeds（42/43/44）× 300 epoch；报告 mean ± std。
- 评测 gallery 为全部 28 实体（不含自身），同一 checkpoint 评所有任务；
  所有结果仍是 3–4 条查询的 smoke-level，不可作统计显著性。

## 结果（test，mean ± std）

| 任务/指标 | entity_level | scaffold_level |
| --- | ---: | ---: |
| 跨模态六方向宏平均 R@1 | 0.037 ± 0.052 | 0.000 ± 0.000 |
| 跨模态六方向宏平均 R@5 | 0.611 ± 0.045 | 0.000 ± 0.000 |
| structure→image R@1 | 0.111 ± 0.157 | 0.000 ± 0.000 |
| image→structure R@1 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 相似检索（同骨架）R@10 | 0.770 ± 0.022 | 1.000 ± 0.000 |
| 功能团识别 F1 | 0.931 ± 0.066 | 0.000 ± 0.000 |
| 知识卡 R@1 / R@5 | 0.000 / 0.778 ± 0.157 | 0.000 / 0.250 |
| 反应物+条件→产物 R@1 / R@5 | 0.585 ± 0.060 / 0.936 ± 0.028 | 0.457 ± 0.095 / 0.850 ± 0.026 |
| 产物→反应记录 R@1 | 0.496 ± 0.038 | 0.356 ± 0.073 |

## 对比：统一模型是否获益？

与之前**独立/专用模型**（单 seed，数字来自相应报告）比较：

| 任务 | 统一 entity-level | 之前专用/单任务 | 结论 |
| --- | ---: | ---: | --- |
| 跨模态宏平均 R@1 | 0.037 | whole-molecule-only 0.278 | 统一后明显下降 |
| 相似检索 test R@10 | 0.770 | 多任务模型 0.810 | 略降 |
| 功能团 test F1 | 0.931 | 多任务模型 1.000 | 略降 |
| 知识卡 test R@5 | 0.778 | 多任务模型 0.333 | 提高，但两者 R@1 都是 0 |
| 反应 test R@1 | 0.585 | 专用 ReactionMatching 0.705 | 下降 |

**结论**：统一单一 checkpoint 的工程目标已达成（同一权重可加载并评所有任务），
但“统一训练是否获益”的答案是 **没有稳定证据，部分任务反而变差**。可能与损失权重/容量/
样本极小及任务间干扰有关。保留这些负结果为后续大样本多 seed 研究提供依据。
这不代表统一基础模型研发完成；P1 数据扩展已在 `docs/scale_expansion.md` 完成数据层
（100k 实体、70,916 反应、2,008 未见骨架），但 100k 规模训练尚未开始。

## 复现

```bash
.venv/bin/python scripts/train_chemretrieval_fm.py --epochs 300
.venv/bin/python scripts/evaluate_chemretrieval_fm.py \
  --checkpoint artifacts/chemretrieval_fm/entity_level_seed42.pt
```

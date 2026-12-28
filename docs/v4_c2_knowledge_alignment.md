# V4 C2 单独知识关联

脚本：`scripts/build_v4_knowledge_texts.py`、`scripts/train_v4_knowledge_alignment.py`；
报告：`reports/v4_knowledge_text_audit.json`、`reports/v4_knowledge_alignment_val.json`。

## 卡类型 / 有效样本

- **属性卡**：100,000（100k properties，去掉 name/cid/iupac_name），84,861 个唯一文本。
- **真实关联卡**：6,760，只含至少一类 BioAssay/PubMed/patent 关联；5,647 个唯一文本，
  178 个重复文本组 → 同组 multi-positive。
- **缺失关联**：93,240（90,000 property-only；rich 内 3,240 无关联）。
  关联检索候选池仅 6,760 张关联卡，**缺失 93,240 不作负例**。
- 去标识：name/CID/iupac_name 不进入输入；关联文本中命中实体名的 3 条
  （assay 标题附带名称）已替换为 `[MOLECULE]`；重建后 name/CID 泄漏检查 = 0。

## 分子 ↔ 知识卡（冻结 GINE+SupCon seed42；20 epoch text tower；val）

| 任务 | 方向 | n query | R@1 | R@5 | R@10 | MRR |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 属性卡 | structure→card | 10000 | .0018 | .0097 | .0152 | .0050 |
| 属性卡 | card→structure | 10000 | .0032 | .0109 | .0180 | .0065 |
| 真实关联卡 | structure→association | 615 | .0016 | .0016 | .0049 | .0020 |
| 真实关联卡 | association→structure | 615 | .0098 | .0455 | .0537 | .0186 |

20 epoch 的 text tower 仍远未学好；因此“知识关联”结果很弱，**不能声称知识对齐有效**。
但任务要求的区分/去标识/缺失样本处理和双向指标已完整记录；候选池没有把缺失关联当负例。

# V4 B2 结构↔文本对齐

脚本：`scripts/train_v4_text_alignment.py`；报告：`reports/v4_text_alignment_val.json`；
5-epoch 存档：`reports/v4_text_alignment_val_e5.json`。

- 结构塔：V4 from-scratch GINE+SupCon seed42（**冻结**）。
- 文本塔：512 维 hashing text features → TextEncoder(512→96→64)，对称 InfoNCE
  temperature .07，batch 1024，AdamW lr 1e-3，50 epochs，V4 train 79,961 条。
- 三个变体分开训练：`name`、`description`（属性模板原文）、`description_deid`。
- `description_deid`：把完全匹配的 `name (PubChem CID n) ` 前缀替换成 `This compound `；
  100k 全成功，name/CID 残留 0；清理后 84,854 个唯一文本，24,628 实体在
  9,482 个重复组（用同组 multi-positive 评估）。

## 50-epoch validation（10,000 queries, all-100k gallery）

| 文本 | structure→text R@1/R@5/R@10/MRR | text→structure R@1/R@5/R@10/MRR |
| --- | --- | --- |
| name（PubChem 真实来源文本） | .0234 / .0896 / .1370 / .0521 | .0414 / .1239 / .1880 / .0775 |
| description（模板原文） | .0108 / .0422 / .0736 / .0254 | .0138 / .0557 / .0898 / .0323 |
| description_deid（去 CID/名称） | .0012 / .0062 / .0129 / .0037 | .0023 / .0110 / .0209 / .0065 |

5 epoch 时 name 为 .0134/.0242，description .0051/.0060，deid .0004/.0023；提升到 50ep
只约翻倍，loss 仍 2.3/3.0/4.5，**远未收敛**，但 epoch 成本仅 .5s，继续堆 epoch 的边际有限。

## 结论

- 冻结 GINE+SupCon + hashing text tower 的**名称对齐仍很弱**（R@1 .023/.041；random ~1e-5）。
  描述模板原文也弱（.011/.014）。
- 去 CID/去名称后掉到 .0012/.0023 → **模板原文的分数明显依赖名称/CID 别名**；
  去标识后模型不能仅靠化学属性文本检索。
- 100k 中名称是 PubChem 的**真实来源短文本**；`description` 是属性模板（非文献原文）。
  rich 10k 只有 assay 名称/PubMed ID，无完整自由文本，未当作真实长文。
- B2 完成但性能**未达到可用**；需要更强的文本编码器/预训练或结构塔联合微调（留到 B4）。

# OCSR image retrieval control (DECIMER-V2)

模型：DECIMER 2.8.1；图像数：28。

流程：结构式图片 → DECIMER SMILES → 标准化 → 精确查表；同时用预测 SMILES 的 Morgan/Tanimoto 检索结构候选。

| 指标 | 数值 |
| --- | ---: |
| 可解析 SMILES 率 | 1.000 |
| 精确 canonical 匹配率 | 0.321 |
| 精确 hash 查找 Top-1 | 0.321 |
| Morgan/Tanimoto 检索 Top-1 | 0.929 |
| Morgan/Tanimoto 检索 Top-5 | 1.000 |
| 预测 SMILES 与真值的平均 Tanimoto | 0.705 |
| 失败/误检数 | 2 |

## 同查询子集对照（val/test）

| split | 图像数 | 精确 canonical 匹配 | 指纹检索 Top-1 | 平均 Tanimoto |
| --- | ---: | ---: | ---: | ---: |
| val | 3 | 0.667 | 1.000 | 0.845 |
| test | 3 | 0.333 | 1.000 | 0.831 |

## 对照解读

这是**专用 OCSR 模型**的图片检索对照组：把图识成 SMILES，再走精确或指纹查找。它不需要端到端视觉-结构对齐训练；与该端的共享表征检索模型不是同一个方法。

## 失败样例

- Phenol:  pred=C1=CC=C(C=C1)[O] nearest=Benzoic Acid tanimoto=0.375
- Aniline:  pred=C1=CC=C(C=C1)[NH] nearest=Toluene tanimoto=0.375

完整明细在 JSON 的 details 数组中。

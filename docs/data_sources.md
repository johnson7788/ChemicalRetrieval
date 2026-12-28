# 数据源评估（ChemRetrieval-FM 第 1–2 周）

评估日期：2026-12-24。原则：先用开放、可持续获取的小规模种子验证数据管线；涉及第三方来源的记录保留逐条来源，不以整体许可替代逐条合规检查。

| 数据源 | 本项目的用途 | 入口/可用字段 | 规模与版本线索 | 许可与注意点 | 本轮决策 |
| --- | --- | --- | --- | --- | --- |
| PubChem | 首批分子、名称、结构、标识符与物化属性 | PUG-REST：CID、Title、MolecularFormula、SMILES、InChIKey、IUPACName、XLogP、TPSA、HBD/HBA 等 | 本轮抽样；全球规模口径见 [PubChem 文档](https://pubchem.ncbi.nlm.nih.gov/docs/)。以每次响应 CID 为准 | 美国联邦政府作品；部分记录转引第三方来源，需保留来源与上游条款 | **首批采用**；种子集 28 个实体 |
| ChEBI | 本体类别、实体定义、自然语言描述 | [`www.ebi.ac.uk/chebi`](https://www.ebi.ac.uk/chebi/)；名称、定义、本体、结构；本轮借用 PubChem 转引的 ChEBI 描述 | 持续发布；具体 release 在正式批量下载时固定 | CC BY 4.0（需署名） | **首批采用**；用于描述文本、类别标签与去重对照 |
| PubChem BioAssay | 分子–生物活性关联、靶点与实验元数据 | PUG-REST BioAssay：AID/SID/CID、活性结果、靶点、实验条件 | 本轮未批量拉取；后续按 AID 固定版本 | 同 PubChem；按试验/沉积者保留来源 | 第二阶段接入；本轮仅记录来源，不声称已覆盖活性 |
| USPTO | 专利中的反应、条件与申请人信息 | 专利全文、影像、公开数据集；反应抽取需自行解析 | 本轮未下载；需固定检索式、日期范围与专利号 | 美国专利文本通常为政府公开信息；影像与第三方标注另核对 | 第二阶段；计划经 ORD 的 USPTO 转换集接入 |
| ORD | 标准化反应记录（反应物/产物/条件/产率） | [`docs.open-reaction-database.org`](https://docs.open-reaction-database.org/en/latest/data.html)；ORD schema、按数据集下载 | 本轮未批量下载；正式使用时记录发布版本/提交哈希 | 数据 CC BY-SA 4.0，代码 Apache 2.0；再分发保留署名与相同许可 | 第二阶段动作来源；本轮不把自造反应当外部数据 |
| PubChemQC | 量子化学性质、3D 构象相关监督 | 3D 结构、HOMO/LUMO 等；[`pubchemqc.riken.jp`](https://pubchemqc.riken.jp/) | 官方论文口径约 8590 万分子（B3LYP/6-31G*//PM6）；本轮未下载 | 论文说明为 CC BY 4.0；固定子集发布号 | 用于后续 3D 编码器评估；本轮不声称已有 3D 覆盖 |

## 种子集与可重建性

- 名称清单：`data/sample/pubchem_names.txt`。
- 重建脚本：`scripts/build_pubchem_sample.py`，仅使用标准库访问 PubChem PUG-REST（属性/图片/描述），保存原始响应摘要与下载时间。
- 种子规模以 `data/sample/manifest.json` 与 `chemretrieval stats` 输出为准（本轮 28 个实体，未声称代表全库）。
- 图片以 300×300 PNG 保存，`locator` 记录原始 URL；它们用于检查图片模态管道，不用于声称已训练视觉模型。
- **反应模态暂为空**：ORD/USPTO 未接入，覆盖率报告会明确显示 0，避免把缺失当完成。

## 尚未宣称完成的部分

全库大规模下载/去重、ChEBI 本体全量对齐、BioAssay 活性覆盖、USPTO 全量解析与 PubChemQC 3D 子集均未在本轮完成；这些是后续数据阶段的输入，不应由种子集统计外推。

# ChemRetrieval-FM v0.1 公开发布

发布日期：2026-12-28。

| 内容 | 地址 |
| --- | --- |
| 代码、训练脚本、前后端、文档与实验记录 | https://github.com/johnson7788/ChemicalRetrieval |
| Hugging Face 模型与模型卡 | https://huggingface.co/johnson/ChemicalRetrieval-FM |
| Hugging Face 数据集与数据卡 | https://huggingface.co/datasets/johnson/ChemicalRetrieval-Data |
| ModelScope 镜像模型 | https://www.modelscope.cn/models/InfoxmedModel/ChemicalRetrieval-FM |
| ModelScope 镜像数据集 | https://www.modelscope.cn/datasets/InfoxmedModel/ChemicalRetrieval-Data |

代码仓采用干净发布快照：原工作仓库包含 10 万张图片和 111MB 的 modalities.jsonl，超过
GitHub 单文件限制，因此数据不进入 Git 历史；完整数据从 Hugging Face 数据集下载，解压到
仓库根目录即可得到 `data/`。

## 获取数据

从 Hugging Face 数据集下载 `ChemicalRetrieval-Data-v0.1.tar.gz`（543 MiB），
SHA-256 为 `636cbe0e71eb0630ae8605d28279b1a8a26bcec0bce07e2ef999bbcd1f0a50e5`。

```bash
tar -xzf ChemicalRetrieval-Data-v0.1.tar.gz
```

## 模型发布范围

模型集合（`ChemicalRetrieval-FM`）包括：

- GINE+SupCon seed42/43/44：同骨架结构检索，64 维分子图向量。
- B3 图像对齐：结构↔图像嵌入，实验性「以图搜库」。
- C1 ReactionMatchingModel：反应物与条件检索已有候选产物。
- 文本对齐三个 seed42 塔与早期 ChemRetrievalFM 统一模型原型（均标为研究实验，不推荐生产）。

统一模型未通过 V4/V5 验收且与 100k 索引未适配，前端不开放；不把旧小样本成绩作为产品结果。
模型与代码用 Apache-2.0；数据保留 PubChem（NCBI/NLM 公共数据）和 ORD（CC-BY-SA-4.0）
的来源与归属要求。详见 Hugging Face 的模型卡与数据集卡（ModelScope 提供镜像）。

## 本地启动

```bash
cd frontend
bun install --frozen-lockfile
bun run build
cd ..
.venv/bin/python -m backend.server
```

打开 http://127.0.0.1:8765 。依赖与模型资产见 `backend/README.md`。

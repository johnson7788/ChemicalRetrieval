# ChemRetrieval-FM

化学检索工作台（v0.1）：本地可部署的 React 前端 + Python 后端。支持分子结构检索、化学结构图识别与以图搜库、反应检索，并可按任务选择自研或开源方法。

## 界面截图

| 分子结构检索 | 图像识别与查库 |
| --- | --- |
| ![分子结构检索](docs/screenshots/structure-search.png) | ![图像识别与查库](docs/screenshots/image-search.png) |

| 反应检索 | 使用帮助 · 模型说明 |
| --- | --- |
| ![反应检索](docs/screenshots/reaction-search.png) | ![使用帮助](docs/screenshots/help-models.png) |

> 技术详解：[博客](docs/technical_blog.md) · [Word 分享文档](docs/ChemRetrieval-FM_技术分享.docx)

## 模型与数据

- **Hugging Face 模型**：https://huggingface.co/johnson/ChemicalRetrieval-FM
- **Hugging Face 数据集**：https://huggingface.co/datasets/johnson/ChemicalRetrieval-Data

模型集合包括 GINE+SupCon（3 seeds）、B3 图像对齐、C1 反应匹配、文本塔与早期统一模型原型；统一模型未通过当前 100k 隔离验证，未接入前端。完整模型卡见 Hugging Face，权重哈希在 `model_manifest.json`。数据包含 100k PubChem 分子、100k 结构图、70,916 条 ORD 反应与评测切分；数据卡见 Hugging Face。

## 启动

```bash
# 数据约 543 MiB；解压到仓库根目录得到 data/
tar -xzf ChemicalRetrieval-Data-v0.1.tar.gz

cd frontend
bun install --frozen-lockfile
bun run build
cd ..
.venv/bin/python -m backend.server
```

打开 http://127.0.0.1:8765 。依赖是 Python 3.12 + RDKit、NumPy、Pillow、PyTorch、可选 DECIMER（独立 `.venv-ocsr` 环境）。详细说明见 [backend/README.md](backend/README.md)、[docs/release_v0.1.md](docs/release_v0.1.md)。

## 当前可用方法

| 任务 | 方法 |
| --- | --- |
| 查同一分子 / 子结构 | RDKit 精确与子图匹配（不替代结构判定） |
| 同骨架 / 指纹相似结构 | GINE+SupCon（自研）；Morgan/Tanimoto（RDKit） |
| 图像识别 | DECIMER-V2（开源，经本地环境） |
| 以图搜库 | B3 图像对齐（自研，实验性） |
| 反应检索 | C1 ReactionMatchingModel（自研）；RDKit 反应物指纹 |

前端入口、图片核对、模型对比、导出与模型/数据说明见 [docs/product_prototype_brief.md](docs/product_prototype_brief.md) 及界面内「使用帮助」。模型只提供研究用途；不要将相似度当概率，不用于医疗、临床或监管决策。

## 目录

```text
src/         模型、编码器、检索与训练框架
scripts/     训练、评测、数据构建脚本
backend/     Python API 服务
frontend/    React 工作台
artifacts/   小型研究权重与配置（大权重从 Hugging Face 获取）
docs/        设计与评测文档
reports/     实验结果与复现记录
tests/       测试
```

## 许可

- 代码与自研模型权重：Apache-2.0（见 [LICENSE](LICENSE)）。
- 数据：PubChem 公共数据（保留逐记录归属）、ORD CC-BY-SA-4.0；详见数据集卡。
- DECIMER 等第三方模型保留其自己的许可，本仓库不包含其权重。

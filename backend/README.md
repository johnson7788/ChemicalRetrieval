# ChemRetrieval-FM 本地工作台

从项目根目录运行。当前机器已有 Python 3.12 项目环境、模型、缓存和 Bun。前端依赖也可用兼容 Vite 7 的 Node 与 npm 安装。

```sh
(cd frontend && bun install --frozen-lockfile && bun run build)
.venv/bin/python -m backend.server
```

打开 http://127.0.0.1:8765/ 。已有前端构建时只需第二行。服务默认只监听回环地址；用 `PORT=8766` 可换端口。开发时另开终端 `cd frontend && bun run dev`，Vite 将 `/api` 转发给默认端口。修改前端后重新构建并刷新；后端变更需重启。这里使用本地 HTTP 服务，不适合直接暴露到公网。

## 本地资源

- 需在当前虚拟环境安装项目及 RDKit、NumPy、Pillow、PyTorch；库与模型不随前端打包。分子库读取 `data/pubchem_100k/entities.jsonl`。精确核验、子结构和 Morgan 使用 RDKit，GINE 使用 `artifacts/v4_gine_super/` 的 seed42 权重。首次查询可能需要构建索引。
- 图像识别需要独立 `.venv-ocsr/bin/python`、DECIMER 和 `.ocsr_cache/DECIMER-V2/DECIMER_model`；仅支持单图 PNG/JPEG（≤8 MiB，≤1200 万像素）。识别结果请手动核对。B3 直接查库需要 `artifacts/v4_image_alignment/finetune_seed42.pt` 以及 `.data_cache/v4_b3_finetune_emb.npy`，只返回相似候选。
- 反应库读取 `data/reactions/ord_50k/reactions.jsonl`。C1 需要 `artifacts/v4_reaction_baseline/reaction_seed42.pt`，按已有产物排序并展示关联记录；指纹检索按反应物匹配，忽略条件。历史统一权重尚未适配当前库，未开放。
- 偏好、最近查询和收藏存于当前浏览器；不保存上传原图。共享机器上建议在设置中关闭并清空历史记录。

## 接口与检查

`GET /api/health`、`/api/models`、`/api/example` 分别提供健康检查、模型可用性和反应示例。POST 均使用 JSON：`/api/preview` 接受 query 和 mode，`/api/draw` 接受 molblock，`/api/image` 接受 image（不含前缀的 Base64）及 model（decimer/b3），`/api/reaction` 接受 reactants、conditions、model（c1/fingerprint）及 limit。

```sh
curl -s http://127.0.0.1:8765/api/search -H 'Content-Type: application/json' \
  -d '{"query":"CC(=O)Oc1ccccc1C(=O)O","mode":"exact","model":"rdkit","limit":10}'
.venv/bin/python -m pytest -o addopts='' -q tests backend
```

`exact` 和 `substructure` 选 `rdkit`；`similarity` 可选 `gine` 或 `morgan`，支持 `exclude: true` 排除同结构。返回数量限制为 1–50。比较模型时请区分余弦分数和指纹 Tanimoto，均不表示识别准确率。

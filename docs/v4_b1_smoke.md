# V4 B1 小规模端到端 smoke

脚本：`scripts/v4_b1_smoke.py`；报告：`reports/v4_b1_smoke.json`；checkpoint/cache：
`artifacts/v4_b1_smoke/`。

- 从 V4 train 抽样 1,024 个实体；batch 64，图片 batch 64，共3模态 mini-batch
  alignment（structure-name / structure-description / structure-image 三个 InfoNCE）。
- 图特征缓存 `sample_graphs.pt`：load 131.8 ms；1024 张图片分批读取 0.38s；
  text 用 512 维 hashing features。
- 一步 backward：68/72 个 requires_grad 参数有有限梯度；缺梯度的 4 个参数是
  `atom_type_head/bond_type_head` 预训练头，retrieval 分支不使用。
- 断点续训/确定性：snapshot restore 后同 batch loss abs diff = **0.0**；
  single checkpoint reload 的 embedding max diff = **0.0**。
- 吞吐：1024 样本 1 epoch **0.50s**，**2,032.6 rows/s**；按同速率线性估计全
  79,961 train 一 epoch **39.3s**（仅估计，实际受读图/缓存/系统负载影响）。
- 峰值 RSS **2.26GB**（macOS ru_maxrss bytes）。
- chunked retrieval：64 queries × all-100k gallery，chunk=32；
  `max_chunk_shape [32,100000]`，max chunk **12.8MB**，避免 100k×100k float32
  **40GB** 全矩阵；chunked top1 与 unchunked 64-query top1 完全一致。
- smoke 使用 V4 from-scratch GINE+SupCon seed42 初始化结构 tower、随机 text/image tower；
  **只验证管线，不作性能结论**。

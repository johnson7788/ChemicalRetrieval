# 反应编码器与产物匹配（第 7–8 周）

查询 = 反应物 + 条件（温度/溶剂/催化剂/试剂）；候选 = 全部 454 个唯一产物；产物不进入查询编码。

## 模型

- 复用图编码器（来自 `artifacts/graph_pretrain/graph.pt`），联合训练。
- ReactionContextEncoder：2 个反应物图向量均值池化 + 条件 512 维 hashing 文本特征 → 适配 → 融合 MLP → 64 维 L2 归一化向量。
- 产物侧：图向量 → product_proj → 64 维归一化向量。
- 损失：对称 InfoNCE（T=0.07）+ 0.5 × 对角匹配 BCE。
- 训练：200 epoch，364 条代表反应（每产物取最高收率一条，避免 InfoNCE 的假负例）。

## 检索结果

| split | reactions | R@1 | R@5 | R@10 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| val | 59 | 0.831 | 0.949 | 1.000 | 0.889 |
| test | 78 | 0.705 | 0.974 | 0.974 | 0.823 |

反向（产物 → 反应记录，候选为全部 750 条反应）：

- val: R@1=0.778, R@5=1.000, MRR=0.862
- test: R@1=0.733, R@5=0.911, MRR=0.820

## 失败样例（test reaction→product Top-1）

- ord:ord-02be984aa68b424aad9a285d9b990afb 真实产物 CN(C)C(=O)c1cc(C2CCCN2c2ccc(F)cc2)c2oc(N3CCOCC3)cc(=O)c2c1 → 预测 CN(C)C(=O)c1cc(C2CCCN2c2cccc(F)c2)c2oc(N3CCOCC3)cc(=O)c2c1（真值排名第 2）
- ord:ord-05c9f5ab86694790884a2465aacb6f95 真实产物 c1ccc(Nc2ncco2)nc1 → 预测 Clc1nccc(Nc2ccncc2)n1（真值排名第 4）
- ord:ord-18a40927a9754d74b579f5f2e9251be2 真实产物 Cc1c(Nc2ccc(OCCN(C)C)cn2)ncnc1-n1cnc2ccccc21 → 预测 COc1nc(Nc2ccc3c(n2)OC(c2nc(C)cs2)CN(C)C3)ccc1-n1cnc(C)c1（真值排名第 12）
- ord:ord-37aa4a46f5494844887cf9e7ccaf1b0d 真实产物 CC(C)(C)OC(=O)N1CCN(c2cccs2)CC1 → 预测 CN(C)c1ccccc1N1CCN(C(=O)OC(C)(C)C)CC1（真值排名第 3）
- ord:ord-3a15989581314d86a106f9d713384402 真实产物 COc1ccc(NC[C@@H](C)O[Si](C)(C)C(C)(C)C)cc1C#N → 预测 Cc1cc(CO)cc(NC(=O)OC(C)(C)C)n1（真值排名第 2）

## 限制

- 这是 ORD 一个 285KB 分片上的 750 条反应（按产物分组切分，454 个唯一产物），不是完整 ORD/USPTO。
- 未做 yield 敏感性分析；每产物最高收率代表反应可能偏向简单实例。
- 这里的“反应决策”只做上下文→产物检索，不是反应产率预测或逆合成。

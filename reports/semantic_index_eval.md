# FAISS 语义索引评测

checkpoint：`artifacts/alignment/whole_molecule_only.pt`；FAISS backend 可用于全部四个模态 gallery。

| 模态索引 | dim | gallery | build_ms | FAISS=NumPy |
| --- | ---: | ---: | ---: | --- |
| structure | 96 | 28 | 90.169 | True |
| image | 96 | 28 | 0.487 | True |
| description | 96 | 28 | 0.01 | True |
| name | 96 | 28 | 0.004 | True |

## 端到端 FAISS 检索（28 条诊断查询）

| 方向 | R@1 | R@5 | R@10 | MRR | 平均延迟 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| structure->image | 0.679 | 0.964 | 0.964 | 0.801 | 0.0039 |
| image->structure | 0.643 | 0.964 | 0.964 | 0.772 | 0.0037 |
| structure->description | 0.714 | 0.964 | 1.000 | 0.817 | 0.0036 |
| description->structure | 0.714 | 1.000 | 1.000 | 0.826 | 0.0038 |
| structure->name | 0.750 | 0.929 | 0.929 | 0.813 | 0.0036 |
| name->structure | 0.714 | 0.929 | 0.929 | 0.800 | 0.0035 |

说明：这里使用全部 28 实体作查询与 gallery，只用于验证 FAISS 索引与向量检索链路；留出集与未见骨架的泛化数字见 frozen 评测报告。

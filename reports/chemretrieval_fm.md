# ChemRetrieval-FM 统一单一 checkpoint（P1）

每个 run 一个 checkpoint（含结构/图像/文本/知识/反应能力），300 epoch × 3 seeds；entity-level 与 scaffold-level 分开训练。

| 协议 | cross-modal test 宏 R@1 | struct→image R@1 | image→struct R@1 | 相似 R@10 | attr F1 | knowledge R@1 | reaction R@1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| entity_level | 0.037 | 0.111 | 0.000 | 0.770 | 0.931 | 0.000 | 0.585 |
| scaffold_level | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.457 |

all-24 指标包含训练查询，不能作泛化证据；完整各 seed、逐方向与失败样例见 JSON。
同一 checkpoint 可统一加载执行各任务；这回答“统一性”，不保证性能优于专用模型。

# V4 R1 逐方向覆盖表

| direction | role | n_query | n_valid | coverage | positive_edges | multi_pos | max_pos |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| structure_to_image | primary | 10000 | 10000 | 1.0 | 10000 | 0 | 1 |
| image_to_structure | primary | 10000 | 10000 | 1.0 | 10000 | 0 | 1 |
| structure_to_name | primary | 10000 | 10000 | 1.0 | 10000 | 0 | 1 |
| name_to_structure | primary | 10000 | 10000 | 1.0 | 10000 | 0 | 1 |
| structure_to_description_deid | primary | 10000 | 10000 | 1.0 | 17514 | 2370 | 34 |
| description_deid_to_structure | primary | 10000 | 10000 | 1.0 | 17514 | 2370 | 34 |
| structure_to_description | ablation | 10000 | 10000 | 1.0 | 10000 | 0 | 1 |
| description_to_structure | ablation | 10000 | 10000 | 1.0 | 10000 | 0 | 1 |
| structure_to_structure_scaffold | guard | 10000 | 7791 | 0.7791 | 533036 | 6937 | 303 |

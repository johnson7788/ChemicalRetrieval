#!/usr/bin/env python3
"""R5 failure branch: retain specialist baselines, no C4, record data needs."""

from __future__ import annotations

import json
from pathlib import Path


def main():
    r4 = json.loads(Path("reports/v4_r4_decision.json").read_text())
    assert r4["seed42_screen_passed"] is False
    out = {
        "name": "v4-r5-failure-branch-v1",
        "branch": "R4 seed42 screen failed -> failure branch",
        "c4_started": False,
        "single_checkpoint_created": False,
        "large_scale_five_task_training": False,
        "retained_specialists": {
            "structure_similarity": "GINE+SupCon seed42 val Hit@1 .877679 (tie-aware test D2 .8818 mean 3 seeds)",
            "oc_sr": "DECIMER-V2 OCSR 1000-val-subset exact .904, Morgan-retrieval top1 .964 (specialist)",
            "image_alignment": "B3 finetune .1326/.1168 val (weak; not production), 128 resolution anomaly",
            "reaction": "C1 reaction-specific val .5035/test .6224",
            "knowledge": "C2 knowledge alignment .0016 weak; not adopted"
        },
        "largest_degradation": {
            "structural_guard": {"drop": -.063879, "from": .877679, "to": .8138},
            "crossmodal_direction": {"direction": "name_to_structure", "drop": -.0076,
                                     "allowed_drop": .02, "note": "largest observed crossmodal drop; within .02 but overall screen fails"}
        },
        "data_needs": [
            "same-scaffold structure protection / a real fix for shared encoder drift",
            "higher-resolution and consistent structure rendering (160→128 reproducibility loss)",
            "multi-positive de-identified description grouping already applied; keep group-safe negatives",
            "more reliable knowledge/reaction supervision; current C1/C2 weak",
            "an external unseen holdout before final confirmation"
        ],
        "holdout_policy": "test and old structure/reaction test scores already viewed; no new external sample; no test-based selection",
        "final_status": "V4 research ends in negative result: no candidate passed R4; specialist baselines retained",
        "decision": "Do not start C4; do not run large five-task training. Re-open only after a new B4 hypothesis that passes seed42 gate.",
        "r4_report": "reports/v4_r4_decision.json",
    }
    Path("reports/v4_r5_failure_decision.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    Path("docs/v4_r5_failure_decision.md").write_text(
        "# V4 R5 失败分支收尾\n\n"
        "- R4 seed42 筛查未过 → **不启动 C4 / 大规模五任务训练**，无 single-weight checkpoint。\n"
        "- 保留专用对照：GINE+SupCon 结构相似度 .877679；OCSR DECIMER 子集 exact .904；B3 图像 .1326/.1168（弱）；C1 反应 .5035；C2 知识 .0016（弱）。\n"
        "- 最大退化：结构 guard −.063879（.877679→.8138）；跨模态最大方向 name→structure −.0076。\n"
        "- 后续数据需求：真正可保结构的共享方案、分辨率一致图像、可靠知识/反应监督、最终外部留出；test 已看过，不能用于再选型。\n"
        "- 结论：V4 否定结论收尾，不进入 C4。\n"
        "- 机器报告：`reports/v4_r5_failure_decision.json`。\n"
    )


if __name__ == "__main__":
    main()

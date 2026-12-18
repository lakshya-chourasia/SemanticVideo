"""
End-to-end Checkpoint 3 runner across V1-V4 and all 20 queries (Q01-Q20):
1. Ensures tiled index exists at `index_tiled` (builds if missing)
2. Saves previous system's pre-rejection results (`--no-reject`) + diagnostics
3. Optionally calibrates rejection thresholds on `--calibration-labels`
4. Runs rejection-enabled search (`answers.json`, `contact_sheet.png`)
5. Writes `comparison_checkpoint3.md` comparing pre-rejection vs post-rejection
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from video_search import (
    calibrate_rejection,
    compare_checkpoint3_answers,
    index_videos,
    search_index,
)


def run_all(
    videos_dir: Path,
    queries_path: Path,
    index_dir: Path,
    model_name: str,
    fps: float,
    device: str,
    calibration_labels: Optional[Path],
) -> None:
    if not (index_dir / "index.pt").exists():
        index_videos(
            videos_dir=videos_dir,
            out_dir=index_dir,
            model_name=model_name,
            mode="tiled",
            fps=fps,
            device_str=device,
        )

    prev_stats = search_index(
        index_dir=index_dir,
        queries_path=queries_path,
        out_path=Path("answers_cp2_baseline.json"),
        ranked_out_path=Path("ranked_cp2_baseline.json"),
        diagnostics_out_path=Path("diagnostics_cp3.json"),
        reject=False,
        device_str=device,
    )

    cal_ids = []
    cal_summary = None
    if calibration_labels is not None and calibration_labels.exists():
        cal_summary = calibrate_rejection(
            diagnostics_path=Path("diagnostics_cp3.json"),
            labels_path=calibration_labels,
            out_config_path=index_dir / "rejection_config.json",
        )
        cal_ids = cal_summary["calibration_ids"]

    new_stats = search_index(
        index_dir=index_dir,
        queries_path=queries_path,
        out_path=Path("answers.json"),
        ranked_out_path=Path("ranked_cp3.json"),
        contact_sheet_path=Path("contact_sheet.png"),
        reject=True,
        device_str=device,
    )

    compare_checkpoint3_answers(
        baseline_answers_path=Path("answers_cp2_baseline.json"),
        improved_answers_path=Path("answers.json"),
        out_md_path=Path("comparison_checkpoint3.md"),
        calibration_ids=cal_ids,
    )
    print(
        json.dumps(
            {
                "previous_system": prev_stats,
                "calibration": cal_summary,
                "checkpoint3_search": new_stats,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Checkpoint 3 rejection pipeline")
    parser.add_argument("--videos", type=Path, default=Path("videos"))
    parser.add_argument("--queries", type=Path, default=Path("queries.json"))
    parser.add_argument("--index", type=Path, default=Path("index_tiled"))
    parser.add_argument("--model", type=str, default="ViT-B/32")
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--calibration-labels", type=Path, default=None)
    args = parser.parse_args()
    run_all(
        args.videos,
        args.queries,
        args.index,
        args.model,
        args.fps,
        args.device,
        args.calibration_labels,
    )

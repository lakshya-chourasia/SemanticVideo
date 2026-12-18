"""
End-to-end Checkpoint 2 runner:
1. Indexes all videos with frozen Checkpoint 1 baseline (`--mode baseline`)
2. Searches all queries (Q01-Q13) and saves baseline answers, ranked evidence, contact sheet
3. Indexes all videos with Checkpoint 2 spatial tiling (`--mode tiled`)
4. Searches all queries (Q01-Q13) and saves improved answers, ranked evidence, contact sheet
5. Writes `comparison.md` with before/after ranked evidence frames and time/memory cost
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from video_search import compare_evidence_rankings, index_videos, search_index


def run_all(
    videos_dir: Path,
    queries_path: Path,
    model_name: str,
    fps: float,
    device: str,
) -> None:
    base_meta = index_videos(
        videos_dir=videos_dir,
        out_dir=Path("index_baseline"),
        model_name=model_name,
        mode="baseline",
        fps=fps,
        device_str=device,
    )
    base_search = search_index(
        index_dir=Path("index_baseline"),
        queries_path=queries_path,
        out_path=Path("answers_baseline.json"),
        ranked_out_path=Path("ranked_baseline.json"),
        contact_sheet_path=Path("contact_sheet_baseline.png"),
        device_str=device,
    )

    tiled_meta = index_videos(
        videos_dir=videos_dir,
        out_dir=Path("index_tiled"),
        model_name=model_name,
        mode="tiled",
        fps=fps,
        device_str=device,
    )
    tiled_search = search_index(
        index_dir=Path("index_tiled"),
        queries_path=queries_path,
        out_path=Path("answers.json"),
        ranked_out_path=Path("ranked_tiled.json"),
        contact_sheet_path=Path("contact_sheet.png"),
        device_str=device,
    )

    compare_evidence_rankings(
        baseline_ranked_path=Path("ranked_baseline.json"),
        improved_ranked_path=Path("ranked_tiled.json"),
        out_md_path=Path("comparison.md"),
        baseline_meta_path=Path("index_baseline/metadata.json"),
        improved_meta_path=Path("index_tiled/metadata.json"),
    )
    print(
        json.dumps(
            {
                "baseline_index": base_meta,
                "baseline_search": base_search,
                "tiled_index": tiled_meta,
                "tiled_search": tiled_search,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Checkpoint 2 baseline vs tiled pipeline")
    parser.add_argument("--videos", type=Path, default=Path("videos"))
    parser.add_argument("--queries", type=Path, default=Path("queries.json"))
    parser.add_argument("--model", type=str, default="ViT-B/32")
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    run_all(args.videos, args.queries, args.model, args.fps, args.device)

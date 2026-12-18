"""
End-to-end Checkpoint 4 runner across V1-V4 and all 24 public queries (Q01-Q24):
1. Builds or reuses tiled index at `index`
2. Runs final search (`answers.json`, `contact_sheet.png`, `diagnostics.json`)
3. Runs baseline (`sequential`) vs improved (`batched`) repeated-search benchmark:
   1 warm-up pass + 3 timed warm passes over all 24 individual queries
4. Writes `benchmark_checkpoint4.json` and `benchmark_checkpoint4.md`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from video_search import benchmark_search, index_videos, search_index


def run_all(
    videos_dir: Path,
    queries_path: Path,
    index_dir: Path,
    model_name: str,
    fps: float,
    device: str,
    warmup_passes: int,
    measured_passes: int,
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

    search_stats = search_index(
        index_dir=index_dir,
        queries_path=queries_path,
        out_path=Path("answers.json"),
        ranked_out_path=Path("ranked_checkpoint4.json"),
        diagnostics_out_path=Path("diagnostics_checkpoint4.json"),
        contact_sheet_path=Path("contact_sheet.png"),
        search_mode="batched",
        device_str=device,
    )

    bench = benchmark_search(
        index_dir=index_dir,
        queries_path=queries_path,
        out_json_path=Path("benchmark_checkpoint4.json"),
        out_md_path=Path("benchmark_checkpoint4.md"),
        warmup_passes=warmup_passes,
        measured_passes=measured_passes,
        device_str=device,
    )
    print(json.dumps({"search": search_stats, "benchmark": bench}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Checkpoint 4 search & repeated-query benchmark")
    parser.add_argument("--videos", type=Path, default=Path("videos"))
    parser.add_argument("--queries", type=Path, default=Path("queries.json"))
    parser.add_argument("--index", type=Path, default=Path("index"))
    parser.add_argument("--model", type=str, default="ViT-B/32")
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--warmup-passes", type=int, default=1)
    parser.add_argument("--measured-passes", type=int, default=3)
    args = parser.parse_args()
    run_all(
        args.videos,
        args.queries,
        args.index,
        args.model,
        args.fps,
        args.device,
        args.warmup_passes,
        args.measured_passes,
    )

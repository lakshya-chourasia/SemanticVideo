"""
CLI entrypoint preserving the Checkpoint 1 / Checkpoint 2 interface:
    python main.py index --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from video_search import compare_evidence_rankings, index_videos, search_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Natural-language video moment search")
    subparsers = parser.add_subparsers(dest="command")

    p_index = subparsers.add_parser("index", help="Sample frames and build disk index")
    p_index.add_argument("--videos", type=Path, required=True, help="Directory containing MP4 clips")
    p_index.add_argument("--out", type=Path, required=True, help="Output index directory")
    p_index.add_argument("--model", type=str, default="ViT-B/32", help="CLIP model identifier")
    p_index.add_argument(
        "--mode",
        type=str,
        choices=("baseline", "tiled"),
        default="tiled",
        help="baseline=Checkpoint 1 CenterCrop(224), tiled=Checkpoint 2 global+2x3 tiles",
    )
    p_index.add_argument("--fps", type=float, default=1.0, help="Uniform sampling rate (frames/s)")
    p_index.add_argument("--batch-size", type=int, default=32, help="Frames per forward batch")
    p_index.add_argument("--device", type=str, default="auto", help="cpu, cuda, or auto")
    p_index.add_argument("--cache-dir", type=str, default="~/.cache/clip", help="Checkpoint cache")

    p_search = subparsers.add_parser("search", help="Query a pre-built index on disk")
    p_search.add_argument("--index", type=Path, required=True, help="Existing index directory")
    p_search.add_argument("--queries", type=Path, required=True, help="Path to queries JSON")
    p_search.add_argument("--out", type=Path, required=True, help="Output answers JSON path")
    p_search.add_argument("--top-k", type=int, default=5, help="Ranked frames saved in --ranked-out")
    p_search.add_argument(
        "--global-weight",
        type=float,
        default=0.35,
        help="Weight on full-frame global score vs. max spatial tile score",
    )
    p_search.add_argument("--device", type=str, default="auto", help="cpu, cuda, or auto")
    p_search.add_argument("--cache-dir", type=str, default="~/.cache/clip", help="Checkpoint cache")
    p_search.add_argument("--contact-sheet", type=Path, default=None, help="Optional contact sheet PNG")
    p_search.add_argument("--ranked-out", type=Path, default=None, help="Optional top-K ranked JSON")

    p_cmp = subparsers.add_parser("compare", help="Compare baseline vs improved ranked evidence")
    p_cmp.add_argument("--baseline-ranked", type=Path, required=True)
    p_cmp.add_argument("--improved-ranked", type=Path, required=True)
    p_cmp.add_argument("--baseline-meta", type=Path, default=None)
    p_cmp.add_argument("--improved-meta", type=Path, default=None)
    p_cmp.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()

    if args.command == "index":
        stats = index_videos(
            videos_dir=args.videos,
            out_dir=args.out,
            model_name=args.model,
            mode=args.mode,
            fps=args.fps,
            batch_size=args.batch_size,
            device_str=args.device,
            download_root=args.cache_dir,
        )
        print(json.dumps(stats, indent=2))
    elif args.command == "search":
        stats = search_index(
            index_dir=args.index,
            queries_path=args.queries,
            out_path=args.out,
            top_k=args.top_k,
            global_weight=args.global_weight,
            device_str=args.device,
            download_root=args.cache_dir,
            contact_sheet_path=args.contact_sheet,
            ranked_out_path=args.ranked_out,
        )
        print(json.dumps(stats, indent=2))
    elif args.command == "compare":
        report = compare_evidence_rankings(
            baseline_ranked_path=args.baseline_ranked,
            improved_ranked_path=args.improved_ranked,
            out_md_path=args.out,
            baseline_meta_path=args.baseline_meta,
            improved_meta_path=args.improved_meta,
        )
        print(report)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

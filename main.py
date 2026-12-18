"""
CLI entrypoint preserving the Checkpoint 1 / 2 / 3 / 4 interface:
    python main.py index --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from video_search import (
    benchmark_search,
    calibrate_rejection,
    compare_checkpoint3_answers,
    compare_evidence_rankings,
    index_videos,
    search_index,
)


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
    p_search.add_argument(
        "--search-mode",
        type=str,
        choices=("batched", "sequential"),
        default="batched",
        help="batched=text-only weights + single prompt batch/query, sequential=full CLIP per-clause passes",
    )
    p_search.add_argument(
        "--no-reject",
        action="store_true",
        help="Disable Checkpoint 3 NOT_FOUND rejection (reproduces Checkpoint 2 FOUND-always mode)",
    )
    p_search.add_argument("--min-score", type=float, default=None, help="Whole-query min threshold")
    p_search.add_argument(
        "--min-clause-score", type=float, default=None, help="Weakest visual clause min threshold"
    )
    p_search.add_argument(
        "--min-color-delta", type=float, default=None, help="Min margin vs competing colors"
    )
    p_search.add_argument(
        "--rejection-config", type=Path, default=None, help="Calibrated rejection thresholds JSON"
    )
    p_search.add_argument("--device", type=str, default="auto", help="cpu, cuda, or auto")
    p_search.add_argument("--cache-dir", type=str, default="~/.cache/clip", help="Checkpoint cache")
    p_search.add_argument("--contact-sheet", type=Path, default=None, help="Optional contact sheet PNG")
    p_search.add_argument("--ranked-out", type=Path, default=None, help="Optional top-K ranked JSON")
    p_search.add_argument(
        "--diagnostics-out", type=Path, default=None, help="Optional clause/color diagnostics JSON"
    )

    p_bench = subparsers.add_parser("benchmark", help="Benchmark sequential vs batched repeated search")
    p_bench.add_argument("--index", type=Path, required=True, help="Existing index directory")
    p_bench.add_argument("--queries", type=Path, required=True, help="Path to queries JSON")
    p_bench.add_argument("--out-json", type=Path, required=True, help="Output JSON metrics path")
    p_bench.add_argument("--out-md", type=Path, default=None, help="Optional Markdown summary path")
    p_bench.add_argument("--warmup-passes", type=int, default=1)
    p_bench.add_argument("--measured-passes", type=int, default=3)
    p_bench.add_argument("--device", type=str, default="auto")
    p_bench.add_argument("--cache-dir", type=str, default="~/.cache/clip")

    p_cal = subparsers.add_parser("calibrate", help="Calibrate rejection thresholds on labeled subset")
    p_cal.add_argument("--diagnostics", type=Path, required=True, help="Diagnostics JSON from search")
    p_cal.add_argument("--labels", type=Path, required=True, help="Small labeled calibration JSON")
    p_cal.add_argument("--out", type=Path, required=True, help="Output rejection_config.json path")
    p_cal.add_argument("--min-color-delta", type=float, default=-0.015)

    p_cmp = subparsers.add_parser("compare", help="Compare baseline vs improved ranked evidence")
    p_cmp.add_argument("--baseline-ranked", type=Path, required=True)
    p_cmp.add_argument("--improved-ranked", type=Path, required=True)
    p_cmp.add_argument("--baseline-meta", type=Path, default=None)
    p_cmp.add_argument("--improved-meta", type=Path, default=None)
    p_cmp.add_argument("--out", type=Path, required=True)

    p_cmp3 = subparsers.add_parser("compare-rejection", help="Compare pre-rejection vs post-rejection")
    p_cmp3.add_argument("--baseline-answers", type=Path, required=True)
    p_cmp3.add_argument("--improved-answers", type=Path, required=True)
    p_cmp3.add_argument("--calibration-ids", type=str, default="")
    p_cmp3.add_argument("--out", type=Path, required=True)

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
            reject=not args.no_reject,
            min_score=args.min_score,
            min_clause_score=args.min_clause_score,
            min_color_delta=args.min_color_delta,
            rejection_config_path=args.rejection_config,
            search_mode=args.search_mode,
            device_str=args.device,
            download_root=args.cache_dir,
            contact_sheet_path=args.contact_sheet,
            ranked_out_path=args.ranked_out,
            diagnostics_out_path=args.diagnostics_out,
        )
        print(json.dumps(stats, indent=2))
    elif args.command == "benchmark":
        report = benchmark_search(
            index_dir=args.index,
            queries_path=args.queries,
            out_json_path=args.out_json,
            out_md_path=args.out_md,
            warmup_passes=args.warmup_passes,
            measured_passes=args.measured_passes,
            device_str=args.device,
            download_root=args.cache_dir,
        )
        print(json.dumps(report, indent=2))
    elif args.command == "calibrate":
        summary = calibrate_rejection(
            diagnostics_path=args.diagnostics,
            labels_path=args.labels,
            out_config_path=args.out,
            min_color_delta=args.min_color_delta,
        )
        print(json.dumps(summary, indent=2))
    elif args.command == "compare":
        report = compare_evidence_rankings(
            baseline_ranked_path=args.baseline_ranked,
            improved_ranked_path=args.improved_ranked,
            out_md_path=args.out,
            baseline_meta_path=args.baseline_meta,
            improved_meta_path=args.improved_meta,
        )
        print(report)
    elif args.command == "compare-rejection":
        cal_ids = [s.strip() for s in args.calibration_ids.split(",") if s.strip()]
        report = compare_checkpoint3_answers(
            baseline_answers_path=args.baseline_answers,
            improved_answers_path=args.improved_answers,
            out_md_path=args.out,
            calibration_ids=cal_ids,
        )
        print(report)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

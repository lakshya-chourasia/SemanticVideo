"""
Automated regression tests for the Checkpoint 2 failure mode investigated:
16:9 surveillance frames (1920x1080) lose far-left/far-right objects (e.g., Q07
fire hydrant on left parking-lot edge, Q06 backpack on right bench) under
standard CLIP CenterCrop(224), whereas overlapping 2x3 spatial tiling preserves them.
"""

import tempfile
import unittest
from pathlib import Path

from video_search import (
    box_contains_point,
    center_crop_box,
    compute_spatial_crops,
    probe_video_info,
    sample_video_frames,
    score_frame_views,
)


class TestSpatialTilingFailureFix(unittest.TestCase):
    def test_center_crop_drops_edge_targets_but_spatial_tiles_capture_them(self):
        width, height = 1920, 1080
        center_box = center_crop_box(width, height)
        crops = compute_spatial_crops(width, height, rows=2, cols=3, overlap=0.15)

        # Q07 fire hydrant (~x=7%, y=48% in V2) and Q06 backpack (~x=79%, y=46% in V1)
        edge_targets = [(0.07, 0.48), (0.79, 0.46)]
        for x_norm, y_norm in edge_targets:
            self.assertFalse(
                box_contains_point(center_box, x_norm, y_norm, width, height),
                f"Expected CenterCrop to exclude edge point ({x_norm}, {y_norm})",
            )
            self.assertTrue(
                any(box_contains_point(b, x_norm, y_norm, width, height) for b in crops),
                f"Expected 2x3 spatial tiling to capture edge point ({x_norm}, {y_norm})",
            )

    def test_score_frame_views_prefers_matching_tile_with_global_anchor(self):
        # Frame 0: distractor with decent global context (0.28) but no edge match (max tile 0.25)
        # Frame 1: target frame with slightly lower global context (0.26) and strong edge tile (0.42)
        scores = score_frame_views(
            global_scores=[0.28, 0.26],
            tile_scores_per_frame=[[0.22, 0.25, 0.21], [0.20, 0.42, 0.19]],
            global_weight=0.35,
        )
        self.assertGreater(scores[1], scores[0])

    def test_ffmpeg_sampling_preserves_timestamps_on_local_clip(self):
        sample_clip = Path("videos/V2.mp4")
        if not sample_clip.exists():
            self.skipTest("Local MP4 files are excluded from public repo")

        info = probe_video_info(sample_clip)
        self.assertEqual(info["width"], 1920)
        self.assertEqual(info["height"], 1080)

        with tempfile.TemporaryDirectory() as tmpdir:
            records = sample_video_frames(sample_clip, Path(tmpdir), fps=1.0)
            self.assertEqual(len(records), 60)
            self.assertEqual(records[0]["video_id"], "V2")
            self.assertEqual(records[0]["time_s"], 0.0)
            self.assertEqual(records[-1]["time_s"], 59.0)

    def test_compare_evidence_rankings_writes_topk_and_cost_table(self):
        import json
        from video_search import compare_evidence_rankings

        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            b_rank = d / "base.json"
            i_rank = d / "imp.json"
            b_meta = d / "b_meta.json"
            i_meta = d / "i_meta.json"
            out_md = d / "comparison.md"

            b_rank.write_text(
                json.dumps({"Q01": [{"rank": 1, "video_id": "V1", "time_s": 4.0, "score": 0.31}]}),
                encoding="utf-8",
            )
            i_rank.write_text(
                json.dumps({"Q01": [{"rank": 1, "video_id": "V1", "time_s": 4.0, "score": 0.34}]}),
                encoding="utf-8",
            )
            b_meta.write_text(
                json.dumps({"frames_processed": 240, "views_per_frame": 1, "total_view_embeddings": 240, "index_size_bytes": 491520, "indexing_time_s": 5.0}),
                encoding="utf-8",
            )
            i_meta.write_text(
                json.dumps({"frames_processed": 240, "views_per_frame": 7, "total_view_embeddings": 1680, "index_size_bytes": 3440640, "indexing_time_s": 32.0}),
                encoding="utf-8",
            )
            text = compare_evidence_rankings(b_rank, i_rank, out_md, b_meta, i_meta)
            self.assertIn("Earlier", text)
            self.assertIn("Time & Memory Cost", text)
            self.assertTrue(out_md.exists())

    def test_checkpoint3_clause_rejection_and_calibration(self):
        import json
        from video_search import (
            build_color_alternatives,
            calibrate_rejection,
            compare_checkpoint3_answers,
            evaluate_rejection,
            extract_visual_clauses,
        )

        clauses = extract_visual_clauses(
            "Find a bright yellow school bus driving past the parked cars."
        )
        self.assertIn("a bright yellow school bus", clauses)
        self.assertIn("the parked cars", clauses)
        alts = build_color_alternatives("a bright yellow school bus")
        self.assertTrue(any("white" in alt for _, alt in alts))

        # Near-match trap: high global score on scene, missing entity clause
        rej_clause, _ = evaluate_rejection(0.26, [0.29, 0.17], [], min_score=0.23, min_clause_score=0.21)
        self.assertTrue(rej_clause)

        # Color contradiction trap: white bus beats bright yellow bus
        rej_color, _ = evaluate_rejection(0.27, [0.25, 0.28], [-0.03], min_color_delta=-0.015)
        self.assertTrue(rej_color)

        # Genuine match: passes global, clause, and color checks
        rej_ok, _ = evaluate_rejection(0.29, [0.26, 0.28], [0.02])
        self.assertFalse(rej_ok)

        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            diag_p = d / "diag.json"
            lbl_p = d / "labels.json"
            cfg_p = d / "cfg.json"
            b_ans = d / "b.json"
            i_ans = d / "i.json"
            cmp_md = d / "cmp.md"

            diag_p.write_text(
                json.dumps(
                    [
                        {"id": "Q01", "best_score": 0.30, "clause_scores": [0.28, 0.27], "min_color_delta": None},
                        {"id": "Q14", "best_score": 0.25, "clause_scores": [0.27, 0.17], "min_color_delta": None},
                        {"id": "Q15", "best_score": 0.28, "clause_scores": [0.24, 0.26], "min_color_delta": 0.01},
                    ]
                ),
                encoding="utf-8",
            )
            lbl_p.write_text(
                json.dumps(
                    [
                        {"id": "Q01", "expected_status": "FOUND"},
                        {"id": "Q14", "expected_status": "NOT_FOUND"},
                    ]
                ),
                encoding="utf-8",
            )
            cal = calibrate_rejection(diag_p, lbl_p, cfg_p)
            self.assertEqual(cal["calibration_balanced_accuracy"], 1.0)
            self.assertEqual(cal["held_out_ids"], ["Q15"])
            self.assertTrue(cfg_p.exists())

            b_ans.write_text(
                json.dumps(
                    [
                        {"id": "Q01", "status": "FOUND", "video_id": "V1", "time_s": 4.0, "score": 0.30},
                        {"id": "Q14", "status": "FOUND", "video_id": "V3", "time_s": 8.0, "score": 0.25},
                    ]
                ),
                encoding="utf-8",
            )
            i_ans.write_text(
                json.dumps(
                    [
                        {"id": "Q01", "status": "FOUND", "video_id": "V1", "time_s": 4.0, "score": 0.30},
                        {"id": "Q14", "status": "NOT_FOUND"},
                    ]
                ),
                encoding="utf-8",
            )
            txt = compare_checkpoint3_answers(b_ans, i_ans, cmp_md, calibration_ids=["Q01", "Q14"])
            self.assertIn("Rejected (`NOT_FOUND`): 1", txt)

    def test_checkpoint4_temporal_order_and_latency_stats(self):
        from video_search import compute_latency_stats, parse_temporal_order, score_temporal_order

        # Before relation: bus crossing before cyclist appears
        p_before = parse_temporal_order(
            "Show the bus crossing in front of the orange lift, before the cyclist appears."
        )
        self.assertIsNotNone(p_before)
        self.assertEqual(p_before["relation"], "before")
        self.assertFalse(p_before["absent_at_target"])

        # After-absent relation: pedestrian after bus and bicycle are gone
        p_gone = parse_temporal_order(
            "Show a pedestrian walking left across the foreground after the bus and bicycle are gone."
        )
        self.assertIsNotNone(p_gone)
        self.assertEqual(p_gone["relation"], "after")
        self.assertTrue(p_gone["absent_at_target"])

        # Synthetic 4-frame timeline in V2:
        # t=15: bus present (0.9 tgt, 0.05 ctx); t=30: cyclist appears (0.2 tgt, 0.9 ctx);
        # t=45: bus/distractor after cyclist (0.92 tgt, 0.1 ctx) -> must NOT beat t=15 for "before"!
        frames = [
            {"video_id": "V2", "time_s": 0.0},
            {"video_id": "V2", "time_s": 15.0},
            {"video_id": "V2", "time_s": 30.0},
            {"video_id": "V2", "time_s": 45.0},
        ]
        before_scores = score_temporal_order(
            frames,
            target_scores=[0.10, 0.90, 0.20, 0.92],
            context_scores=[0.05, 0.05, 0.95, 0.05],
            relation="before",
        )
        self.assertGreater(before_scores[1], before_scores[3])

        # For "after": frame after context peak (t=45) must beat earlier frame (t=15)
        after_scores = score_temporal_order(
            frames,
            target_scores=[0.10, 0.92, 0.20, 0.90],
            context_scores=[0.05, 0.05, 0.95, 0.05],
            relation="after",
            absent_at_target=True,
        )
        self.assertGreater(after_scores[3], after_scores[1])

        stats = compute_latency_stats([10.0, 20.0, 30.0, 40.0, 100.0])
        self.assertEqual(stats["median_ms"], 30.0)
        self.assertEqual(stats["p95_ms"], 100.0)


if __name__ == "__main__":
    unittest.main()

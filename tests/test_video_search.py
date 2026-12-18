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


if __name__ == "__main__":
    unittest.main()

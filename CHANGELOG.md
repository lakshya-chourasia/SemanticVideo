# Changelog

## [0.4.0] - Checkpoint 4 (Event-Order Retrieval & Repeated-Search Optimization)
### Added
- **Cross-Frame Event Ordering (`video_search.py`):** `parse_temporal_order` and within-video causal/future scorer `score_temporal_order` handling `"before"`, `"after"`, and `"after ... gone"` ordering constraints (`Q05`, `Q22`, `Q23`, `Q24`) without hardcoding query IDs or annotations.
- **Repeated-Search Optimization:** Added `CLIPTextEncoder` (`clip/model.py`, `clip/hub.py` `<model>_text_only.pt` state cache) to skip loading the vision tower at search time, and `--search-mode batched` packing all query + temporal + clause + color-alternative prompts into one `encode_text` forward pass per query (`--search-mode sequential` preserves the baseline on the same device, query list, and resolution policy).
- **Benchmarking & Reporting:** Added `main.py benchmark`, `run_checkpoint4.py`, `CHECKPOINT4_REPORT.md`, CUDA synchronization before timer reads, 1 warm-up pass + 3 timed individual-query passes (`warm_median_ms`, `warm_p95_ms`, `cold_start_ms`), and explicit caching disclosure.
- **Queries & Tests:** Updated `queries.json` to all 24 public queries (`Q01`–`Q24`), saved `queries_checkpoint4.json`, and added `test_checkpoint4_temporal_order_and_latency_stats`.

## [0.3.0] - Checkpoint 3 (Absent & Contradictory Detail Rejection)
### Rejection Rule & Selection Rationale
- Near-match queries (`Q14` cyclist in gym, `Q16` bright yellow school bus vs. white bus in `V2`, `Q18` yellow helmet in hallway, `Q20` red bicycle beside pink waiting-room bench) score high globally on matching scene context (`gym`, `parked cars`, `hallway`, `pink bench`).
- Implemented general three-part rejection in `video_search.py` (`evaluate_rejection`):
  1. Whole-query threshold (`best_score < min_score`, default `0.23`).
  2. Compositional clause grounding (`min(clause_scores) < min_clause_score`, default `0.21`) over syntactically split entity/attribute/scene phrases evaluated across all spatial tiles of the top candidate frame.
  3. Color-contrast check (`min_color_delta < -0.015`) checking whether competing primary colors outscore the requested color modifier on the candidate frame.
- Rejected queries emit `{"id": ..., "status": "NOT_FOUND"}`; accepted queries preserve the original `FOUND` schema.

### Calibration & Evaluation Separation
- Added `main.py calibrate` (`calibrate_rejection`) to tune `(min_score, min_clause_score)` on a small user-labeled calibration file while enforcing `tp > 0` (preventing all-reject solutions) and reporting held-out query IDs separately.
- Added `--no-reject` on `main.py search`, `main.py compare-rejection`, `run_checkpoint3.py`, and `test_checkpoint3_clause_rejection_and_calibration` in `tests/test_video_search.py`.

## [0.2.0] - Checkpoint 2 (Multi-Scale Spatial Tiling & Comparison)
### Root-Cause Inspection (`V1`–`V4`)
- All four clips are 16:9 CCTV footage (`1920x1080` for `V1`–`V3`, `1920x1072` for `V4`, 30 fps, 60s).
- Standard CLIP evaluation preprocessing (`Resize(224) + CenterCrop(224)`) keeps only the centered 1:1 region (`x ∈ [21.9%, 78.1%]`), cropping out far-left and far-right objects (`Q07` fire hydrant at ~7% width in `V2`, `Q06` camouflage backpack at ~79% width in `V1`) and shrinking small regions (`Q08`/`Q12` drink table in `V3`, `Q09`/`Q13` snack table and `Q11` shoes/bag in `V4`).

### Prediction & Change
- **Prediction:** Replacing `CenterCrop(224)` with a letterboxed full-frame view plus an overlapping 2×3 grid of spatial crops (7 views/frame, scored as `0.35 * global + 0.65 * max_tile`) will recover small and edge-located targets without discarding scene context needed for `Q01`–`Q05`.
- **Potential Regression Risk:** Queries requiring negative/temporal ordering (`Q05`: *"after the bus and bicycle are gone"*) or wide-room context (`Q01`) can over-index on a single local tile if `global_weight` is too small; `0.35` anchors global frame semantics.
- **Time & Memory Cost:** Encoding 7 views per frame instead of 1 increases indexing compute and index embedding storage by **7×** (e.g., for 240 frames at 512-d float32: `0.49 MB` baseline vs. `3.44 MB` tiled embeddings before serialization metadata).

### Added
- `video_search.py`: `compute_spatial_crops`, `center_crop_box`, `box_contains_point`, `score_frame_views`, `build_contact_sheet`, `compare_evidence_rankings`, `--mode baseline|tiled`.
- `main.py`: Preserved `index` and `search` CLI; added `compare` subcommand and `--contact-sheet` / `--ranked-out` outputs.
- `tests/test_video_search.py`: Automated regression test for edge-crop omission vs. 2×3 spatial tiling coverage, tile+global scoring, and `ffmpeg` timestamp preservation.
- `queries_checkpoint1.json`, `queries_checkpoint2.json`, and combined `queries.json` (`Q01`–`Q13`).

## [0.1.0] - Checkpoint 1 (CLIP Baseline & Paper Implementation)
- Implemented CLIP dual-encoder architectures, loss, BPE tokenizer, training script (`train.py`), evaluation suite (`eval_suite.py`), pretrained weight loader (`clip/hub.py`), and baseline 1 fps video indexing/search pipeline (`--mode baseline`).

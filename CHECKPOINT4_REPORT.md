# Checkpoint 4 Technical Report — Repeated Search & Event Ordering

## 1. Bottleneck & Optimization
- **Bottleneck Identified:** In repeated search (`main.py search`), two overheads dominated per-query and cold-start cost even though the visual index (`index.pt`) is fixed:
  1. **Cold-Start Weight Overhead (`clip/hub.py`):** Reloading the full CLIP checkpoint (`CLIP`) allocates and deserializes both the vision encoder (~88M parameters on `ViT-B/32`) and text encoder even though search only runs `encode_text`.
  2. **Sequential Per-Clause `encode_text` Calls (`video_search.py`):** Evaluating each query ran separate Transformer forward passes for `[full_query]`, `[temporal target/context]`, each decomposed visual clause, and each color-contrast set.
- **Measured Change (`--search-mode batched` vs `--search-mode sequential`):**
  - Added `CLIPTextEncoder` (`clip/model.py`, `clip/hub.py`) caching a compact `<model>_text_only.pt` state dict and loading only text parameters at search time.
  - Packed every query's `[full_query, target, context, clauses..., color_alternatives...]` into **one batched `encode_text` forward pass** per query while keeping exact cosine scoring, temporal ordering, and rejection logic unchanged on the same index, device, query list (`Q01`–`Q24`), and `tiled` resolution policy.
- **Caching Disclosure & GPU Timing:** Across warm passes, the precomputed frame embeddings (`index.pt`), text-encoder weights, and 49,152-BPE tokenizer remain resident in memory. **No query embeddings or query answers are cached**—text feature extraction, similarity scoring, temporal ordering, and clause/color verification execute fresh on every individual query, with `torch.cuda.synchronize()` called before every timer read on GPU.
- **Evidence Quality Trade-Off:** None expected beyond float32 batching rounding (`<1e-6`), verified directly by `quality_parity` in `benchmark_checkpoint4.json`.
- **Reproducing Measurements (`python run_checkpoint4.py`):** Populate `benchmark_checkpoint4.json` and `benchmark_checkpoint4.md` in a PyTorch environment via:
  ```bash
  pip install -r clip/requirements.txt
  python run_checkpoint4.py
  ```

## 2. Temporal Event-Order Queries (`Q05`, `Q22`, `Q23`, `Q24`)
- Single-frame matching ignores whether a prerequisite event occurred *before* (`after` relation) or *after* (`before` relation) the target frame.
- `parse_temporal_order` splits general `"before"` / `"after"` clauses without hardcoded query IDs, and `score_temporal_order` computes strictly **within-video** running past peaks (`max_{t' < t}`) and future peaks (`max_{t' > t}`), penalizing frames where a `"gone"` event is still visible (`Q05`).

## 3. Two Timestamped Failure Analyses (Original Footage)
1. **`V2.mp4` (`Q07`, `00:00`–`00:59`, small red fire hydrant at `x ≈ 7%, y ≈ 48%`; `Q22`, bus `00:13`–`00:23` vs. cyclist `00:28`–`00:38`):**
   - *Failure Mechanism:* Standard `Resize(224) + CenterCrop(224)` removes the left/right 21.9% of `1920x1080` frames, cropping out the far-left hydrant (`Q07`) completely. Independently, `"bus ... before cyclist"` (`Q22`) can confuse frames after the cyclist (`00:40+`) if context is not causally ordered within `V2`.
   - *Resolution:* 2×3 overlapping spatial tiling captures the far-left edge, and `score_temporal_order(..., relation="before")` scores `V2` frames around `00:16`–`00:20` higher because `future_peak("cyclist")` peaks at `00:28`–`00:38`.
2. **`V4.mp4` (`Q11` / `Q23`, customer bending over bag vs. upright again with bag on shoulder at snack table):**
   - *Failure Mechanism:* `"After bending down over a black bag, show the customer upright again..."` (`Q23`) contains strong visual tokens for `"bending down over a black bag"`, causing single-frame similarity to peak **during** the bend instead of the subsequent upright moment.
   - *Resolution:* Decomposing `"bending down over a black bag"` as the `after` context rewards upright frames at the snack table occurring **after** the earlier bending peak in `V4`.

## 4. AI / Agent Decision Log Summary
- **Suggestion Considered & Modified:** Initially considered caching encoded query-text embeddings across warm passes to minimize repeated-search latency. **Rejected** query-embedding caching because Checkpoint 4 explicitly requires feature extraction and verification to be included in warm query timings; **modified** to intra-query prompt batching (`--search-mode batched`) + text-only weight loading (`CLIPTextEncoder`), preserving honest per-query feature extraction while reducing cold-start memory and Transformer launch overhead.

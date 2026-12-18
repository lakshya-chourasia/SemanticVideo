# CLIP & Semantic Video Moment Retrieval

PyTorch implementation of **Learning Transferable Visual Models From Natural Language Supervision** (Radford et al., ICML 2021, `docs/radford21a_2a495296.pdf`) together with the natural-language video moment search pipeline (`main.py`, `video_search.py`) across Checkpoints 1–4 (`docs/START_HERE.md`, `docs/CHECKPOINT2.md`, `docs/CHECKPOINT3.md`, `docs/CHECKPOINT4.md`).

## Setup

Install Python dependencies in a Python 3.10+ environment (with `ffmpeg` and `ffprobe` on `PATH`):

```bash
pip install -r clip/requirements.txt
```

(Also listed in `pyproject.toml`.) Original `.mp4` clips are excluded from Git via `.gitignore`; keep `videos/CREDIT_V1_V2.txt` and `videos/CREDIT_V3_V4.txt` alongside the local clips (MEVA dataset, CC-BY 4.0).

## Video Retrieval CLI (Checkpoints 1–4)

Every checkpoint uses the exact same two commands from the repository root:

```bash
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

- Genuine matches return `{"id": "...", "status": "FOUND", "video_id": "...", "time_s": ..., "score": ...}`.
- Rejected queries (absent or contradictory details) return `{"id": "...", "status": "NOT_FOUND"}`.

### Reproducing Checkpoints 2, 3 & 4

```bash
# Checkpoint 2 (before vs after spatial tiling across V1-V4)
python run_checkpoint2.py

# Checkpoint 3 (saves pre-rejection results, optionally calibrates, runs rejection across Q01-Q20)
python run_checkpoint3.py

# Checkpoint 4 (builds/reuses index, produces answers.json + contact_sheet.png, runs sequential vs batched benchmark)
python run_checkpoint4.py
# Or benchmark directly on an existing index:
python main.py benchmark --index index --queries queries.json --out-json benchmark_checkpoint4.json --out-md benchmark_checkpoint4.md
```

- **Sampling strategy:** Uniform `1.0` fps (`ffmpeg -vf fps=1.0`, `60` frames per 1-minute clip) with `time_s = frame_index / fps` relative to the MP4 start.
- **Temporal ordering:** `parse_temporal_order` + `score_temporal_order` enforce within-video causal (`after`) and future (`before`) context peaks (`Q05`, `Q22`–`Q24`).
- **Rejection rule (`evaluate_rejection`):** Rejects as `NOT_FOUND` if `best_score < min_score` (`0.23`), weakest decomposed visual clause `< min_clause_score` (`0.21`), or competing color outscores requested color (`color_delta < -0.015`).
- **Repeated-search optimization:** `--search-mode batched` (default) loads text-only weights (`CLIPTextEncoder`) and packs all prompts per query into one `encode_text` pass while recomputing text features and verification on every query (`--search-mode sequential` preserves the multi-pass full-model baseline).

## Repository Structure

- `main.py` / `video_search.py` — Indexing, search, temporal ordering, rejection/calibration, contact sheet, and benchmarking CLI.
- `run_checkpoint2.py`, `run_checkpoint3.py`, `run_checkpoint4.py` — End-to-end runners.
- `clip/` — `CLIP`, `CLIPTextEncoder`, symmetric loss, BPE tokenizer, dataset/transforms, prompts, zero-shot, baselines, and checkpoint hub.
- `train.py` / `eval_suite.py` — From-scratch pre-training and evaluation/audit utilities.
- `queries_checkpoint1.json` (`Q01`–`Q05`), `queries_checkpoint2.json` (`Q06`–`Q13`), `queries_checkpoint3.json` (`Q14`–`Q20`), `queries_checkpoint4.json` (`Q21`–`Q24`), and `queries.json` (`Q01`–`Q24`).
- `tests/test_video_search.py` / `tests/test_clip.py` — Automated tests for spatial tiling, rejection/calibration, temporal ordering, latency stats, and CLIP modules.
- `CHECKPOINT4_REPORT.md`, `AGENT_LOG.md`, `CHANGELOG.md` — Report, experiment checks, failure analyses, and decision history.

## Verification

```bash
python3 -m unittest -v tests.test_video_search
python3 -m unittest discover -s tests   # requires dependencies in clip/requirements.txt
```

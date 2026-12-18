# CLIP & Semantic Video Moment Retrieval

PyTorch implementation of **Learning Transferable Visual Models From Natural Language Supervision** (Radford et al., ICML 2021, `docs/radford21a_2a495296.pdf`) together with the natural-language video moment search pipeline (`main.py`, `video_search.py`) across Checkpoints 1–3 (`docs/START_HERE.md`, `docs/CHECKPOINT2.md`, `docs/CHECKPOINT3.md`).

## Setup

Install Python dependencies in a Python 3.10+ environment (with `ffmpeg` and `ffprobe` on `PATH`):

```bash
pip install -r clip/requirements.txt
```

(Also listed in `pyproject.toml`.) Original `.mp4` clips are excluded from Git via `.gitignore`; keep `videos/CREDIT_V1_V2.txt` and `videos/CREDIT_V3_V4.txt` alongside the local clips (MEVA dataset, CC-BY 4.0).

## Video Retrieval CLI (Checkpoint 1, 2 & 3)

Every checkpoint uses the same CLI interface from the repository root:

```bash
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

- Genuine matches return `{"id": "...", "status": "FOUND", "video_id": "...", "time_s": ..., "score": ...}`.
- Rejected queries (no matching evidence or contradictory detail) return `{"id": "...", "status": "NOT_FOUND"}`.

### Reproducing Checkpoint 2 & Checkpoint 3 Pipelines

```bash
# Checkpoint 2 (before vs after spatial tiling across V1-V4)
python run_checkpoint2.py

# Checkpoint 3 (saves pre-rejection results, optionally calibrates on a labeled subset, runs rejection across Q01-Q20)
python run_checkpoint3.py
# Or with an explicit calibration subset JSON (kept separate from held-out queries in comparison_checkpoint3.md):
python run_checkpoint3.py --calibration-labels calibration_labels.json
```

- **Sampling strategy:** Uniform `1.0` fps (`ffmpeg -vf fps=1.0`, `60` frames per 1-minute clip) with `time_s = frame_index / fps` relative to the MP4 start.
- **Ranking score meaning:** Cosine similarity in `[-1.0, 1.0]` between L2-normalized CLIP text embeddings (`"a photo of <query>"`) and image embeddings (`dot(img, txt)` in `baseline`; `0.35 * global_sim + 0.65 * max_tile_sim` in `tiled`).
- **Rejection rule (`evaluate_rejection`):** Rejects as `NOT_FOUND` if `best_score < min_score` (`0.23`), if the weakest decomposed visual clause falls below `min_clause_score` (`0.21`), or if a competing primary color beats a requested color modifier (`color_delta < -0.015`). Use `--no-reject` on `main.py search` to reproduce the pre-rejection system, and `main.py calibrate` to tune thresholds on a labeled calibration split.
- **Model & weights:** Official CLIP `ViT-B/32` (`ViT-B-32.pt` downloaded via `clip/hub.py`) and 49,152-merge BPE vocabulary (`clip/bpe_simple_vocab_16e6.txt.gz`).

## Repository Structure

- `main.py` / `video_search.py` — Video indexing, search, rejection/calibration, contact-sheet rendering, and comparison CLI.
- `run_checkpoint2.py` / `run_checkpoint3.py` — End-to-end runners for Checkpoint 2 and Checkpoint 3.
- `clip/` — `CLIP` models (`model.py`), symmetric contrastive loss (`loss.py`), BPE tokenizer (`tokenizer.py`), dataset/transforms (`dataset.py`), prompts (`prompts.py`), zero-shot (`zero_shot.py`), ablation baselines (`baselines.py`), and checkpoint hub (`hub.py`).
- `train.py` / `eval_suite.py` — From-scratch pre-training and evaluation/audit utilities.
- `queries_checkpoint1.json` (`Q01`–`Q05`), `queries_checkpoint2.json` (`Q06`–`Q13`), `queries_checkpoint3.json` (`Q14`–`Q20`), and combined `queries.json` (`Q01`–`Q20`).
- `tests/test_video_search.py` / `tests/test_clip.py` — Automated tests for spatial tiling, rejection/calibration logic, video sampling, and CLIP modules.
- `AGENT_LOG.md` / `CHANGELOG.md` — Experiment checks, root-cause/rejection notes, and change history.

## Verification

```bash
python3 -m unittest -v tests.test_video_search
python3 -m unittest discover -s tests   # requires dependencies in clip/requirements.txt
```

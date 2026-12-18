# CLIP & Semantic Video Moment Retrieval

PyTorch implementation of **Learning Transferable Visual Models From Natural Language Supervision** (Radford et al., ICML 2021, `docs/radford21a_2a495296.pdf`) together with the natural-language video moment search pipeline (`main.py`, `video_search.py`) for Checkpoint 1 and Checkpoint 2 (`docs/START_HERE.md`, `docs/CHECKPOINT2.md`).

## Setup

Install Python dependencies in a Python 3.10+ environment (with `ffmpeg` and `ffprobe` on `PATH`):

```bash
pip install -r clip/requirements.txt
```

(Also listed in `pyproject.toml`.) Original `.mp4` clips are excluded from Git via `.gitignore`; keep `videos/CREDIT_V1_V2.txt` and `videos/CREDIT_V3_V4.txt` alongside the local clips (MEVA dataset, CC-BY 4.0).

## Video Retrieval CLI (Checkpoint 1 & Checkpoint 2)

Both checkpoints use the same CLI interface from the repository root:

```bash
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

### Reproducing Frozen Baseline vs. Improved Pipeline

```bash
# One-command Checkpoint 2 end-to-end run (runs baseline, tiled, contact sheets, and comparison.md)
python run_checkpoint2.py

# Or run each step manually:
# 1. Frozen Checkpoint 1 baseline (ViT-B/32, 1 fps, CenterCrop(224))
python main.py index --videos videos --out index_baseline --mode baseline
python main.py search --index index_baseline --queries queries.json --out answers_baseline.json \
  --ranked-out ranked_baseline.json --contact-sheet contact_sheet_baseline.png

# 2. Checkpoint 2 improvement (1 letterboxed global view + 2x3 overlapping tiles = 7 views/frame)
python main.py index --videos videos --out index_tiled --mode tiled
python main.py search --index index_tiled --queries queries.json --out answers.json \
  --ranked-out ranked_tiled.json --contact-sheet contact_sheet.png

# 3. Compare exact same ranked evidence frames before vs. after + time/memory cost
python main.py compare --baseline-ranked ranked_baseline.json --improved-ranked ranked_tiled.json \
  --baseline-meta index_baseline/metadata.json --improved-meta index_tiled/metadata.json \
  --out comparison.md
```

- **Sampling strategy:** Uniform `1.0` fps (`ffmpeg -vf fps=1.0`, `60` frames per 1-minute clip) with `time_s = frame_index / fps` relative to the MP4 start.
- **Ranking score meaning:** Cosine similarity in `[-1.0, 1.0]` between L2-normalized CLIP text embeddings (`"a photo of <query>"`) and image embeddings (`dot(img, txt)` in `baseline`; `0.35 * global_sim + 0.65 * max_tile_sim` in `tiled`).
- **Model & weights:** Official CLIP `ViT-B/32` (`ViT-B-32.pt` downloaded via `clip/hub.py`) and 49,152-merge BPE vocabulary (`clip/bpe_simple_vocab_16e6.txt.gz`). Indexing metadata (`device`, `frames_processed`, `index_size_bytes`, `indexing_time_s`) is saved to `<index>/metadata.json` and search prints warm query latency.

## Repository Structure

- `main.py` / `video_search.py` — Video indexing, search, contact-sheet rendering, and before/after ranking comparison CLI.
- `clip/` — `CLIP` models (`model.py`), symmetric contrastive loss (`loss.py`), BPE tokenizer (`tokenizer.py`), dataset/transforms (`dataset.py`), prompts (`prompts.py`), zero-shot (`zero_shot.py`), ablation baselines (`baselines.py`), and checkpoint hub (`hub.py`).
- `train.py` / `eval_suite.py` — From-scratch pre-training and evaluation/audit utilities.
- `queries_checkpoint1.json`, `queries_checkpoint2.json`, `queries.json` — Query sets (`Q01`–`Q05`, `Q06`–`Q13`, and combined `Q01`–`Q13`).
- `tests/test_video_search.py` / `tests/test_clip.py` — Automated tests for spatial tiling failure mode, video sampling, and CLIP modules.
- `AGENT_LOG.md` / `CHANGELOG.md` — Experiment checks, root-cause notes, and change history.

## Verification

```bash
python3 -m unittest -v tests.test_video_search
python3 -m unittest discover -s tests   # requires dependencies in clip/requirements.txt
```

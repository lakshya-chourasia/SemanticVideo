# Agent Log

## Checkpoint 1 Setup & Verification
- **Instruction:** Implement the semantic video retrieval CLI (`python main.py index` and `python main.py search`) over the PyTorch CLIP implementation (`clip/`) while keeping original MP4s out of the public repository and preserving MEVA CC-BY 4.0 credit files alongside the clips.
- **Check Run:** Inspected all four clips with `ffprobe` (`V1`–`V3`: `1920x1080`, 30 fps, 60.0s; `V4`: `1920x1072`, 30 fps, 60.0s) and verified `ffmpeg` uniform 1.0 fps extraction plus `py_compile` across all Python modules.
- **Decision:** Chose uniform `1.0` fps frame sampling (`60` frames per 1-minute clip, `240` frames total across `V1`–`V4`) with timestamps computed as `frame_index / fps` relative to each MP4 start, ignored `*.mp4` and `index*/` in `.gitignore`, and kept `CREDIT_V1_V2.txt` and `CREDIT_V3_V4.txt` inside `videos/` and `docs/`.

## Checkpoint 2 Investigation & Spatial Tiling
- **Instruction:** Expand search to all four clips (`V1`–`V4`) and queries `Q01`–`Q13`, investigate a miss caused by the Checkpoint 1 baseline pipeline on the original footage, implement a targeted fix preserving the `main.py` CLI interface, and add an automated test for the investigated failure.
- **Check Run:** Checked `CenterCrop(224)` geometry against `1920x1080` surveillance frames (`V1`–`V4`) and executed `python3 -m unittest -v tests.test_video_search` (3/3 tests passed, including real `ffmpeg` sampling on `videos/V2.mp4`).
- **Decision:** Standard `Resize(224) + CenterCrop(224)` drops ~21.9% on both left and right edges of `1920x1080` frames (excluding edge targets such as `Q07`'s far-left fire hydrant in `V2` and `Q06`'s far-right backpack in `V1`, while compressing `Q08`/`Q09`/`Q11`/`Q12` details). Added `--mode tiled` (1 letterboxed full-frame view + 2×3 overlapping spatial tiles, weighted `0.35 * global + 0.65 * max_tile`) while keeping `--mode baseline` for frozen Checkpoint 1 comparison via `main.py compare`.

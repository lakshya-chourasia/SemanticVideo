"""
Semantic video moment retrieval built on CLIP (`clip/`):
- Checkpoint 1 (`--mode baseline`): 1 fps sampling + standard CLIP Resize/CenterCrop(224)
- Checkpoint 2 (`--mode tiled`): full-frame letterbox + 2x3 overlapping spatial tiles
  so small/off-center objects (left/right edges of 16:9 CCTV frames) are preserved.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def extract_video_id(video_path: Path) -> str:
    """Returns clip identifier from filename (files are named by video ID)."""
    return video_path.stem


def list_video_files(videos_dir: Path) -> List[Path]:
    if not videos_dir.exists():
        raise FileNotFoundError(f"Videos directory not found: {videos_dir}")
    files = [
        p
        for p in sorted(videos_dir.iterdir())
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    ]
    if not files:
        raise ValueError(f"No video files found in {videos_dir}")
    return files


def probe_video_info(video_path: Path) -> Dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,duration,nb_frames",
        "-of",
        "json",
        str(video_path),
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    data = json.loads(res.stdout)
    stream = data["streams"][0]
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "duration_s": float(stream.get("duration", 0.0)),
    }


def sample_video_frames(
    video_path: Path,
    frames_dir: Path,
    fps: float = 1.0,
) -> List[Dict[str, Any]]:
    """
    Uniformly samples frames from `video_path` at `fps` frames/second using ffmpeg
    and preserves timestamp `time_s` relative to the start of the MP4.
    """
    video_id = extract_video_id(video_path)
    out_dir = frames_dir / video_id
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("frame_*.jpg"):
        old.unlink()

    pattern = str(out_dir / "frame_%05d.jpg")
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps}",
        "-q:v",
        "2",
        pattern,
    ]
    subprocess.run(cmd, check=True)

    extracted = sorted(out_dir.glob("frame_*.jpg"))
    records: List[Dict[str, Any]] = []
    for idx, frame_path in enumerate(extracted):
        records.append(
            {
                "video_id": video_id,
                "frame_index": idx,
                "time_s": round(idx / fps, 3),
                "frame_path": str(frame_path),
            }
        )
    return records


def center_crop_box(width: int, height: int) -> Tuple[int, int, int, int]:
    """
    Returns pixel bounding box (x0, y0, x1, y1) retained by standard CLIP
    `Resize(short_edge) + CenterCrop(short_edge)` on the source frame.
    """
    side = min(width, height)
    x0 = (width - side) // 2
    y0 = (height - side) // 2
    return (x0, y0, x0 + side, y0 + side)


def compute_spatial_crops(
    width: int,
    height: int,
    rows: int = 2,
    cols: int = 3,
    overlap: float = 0.15,
) -> List[Tuple[int, int, int, int]]:
    """
    Generates an overlapping (rows x cols) grid of bounding boxes covering
    100% of the frame width and height, preserving small objects near frame edges.
    """
    if rows < 1 or cols < 1:
        raise ValueError("rows and cols must be >= 1")
    tile_w = int(math.ceil(width / (cols - (cols - 1) * overlap))) if cols > 1 else width
    tile_h = int(math.ceil(height / (rows - (rows - 1) * overlap))) if rows > 1 else height

    xs = (
        [0]
        if cols == 1
        else [int(round(i * (width - tile_w) / (cols - 1))) for i in range(cols)]
    )
    ys = (
        [0]
        if rows == 1
        else [int(round(j * (height - tile_h) / (rows - 1))) for j in range(rows)]
    )

    boxes: List[Tuple[int, int, int, int]] = []
    for y0 in ys:
        for x0 in xs:
            x1 = min(width, x0 + tile_w)
            y1 = min(height, y0 + tile_h)
            boxes.append((max(0, x0), max(0, y0), x1, y1))
    return boxes


def box_contains_point(
    box: Tuple[int, int, int, int],
    x_norm: float,
    y_norm: float,
    width: int,
    height: int,
) -> bool:
    """Checks whether normalized coordinate (x_norm, y_norm) falls inside pixel `box`."""
    px = x_norm * width
    py = y_norm * height
    x0, y0, x1, y1 = box
    return x0 <= px <= x1 and y0 <= py <= y1


def score_frame_views(
    global_scores: Sequence[float],
    tile_scores_per_frame: Sequence[Sequence[float]],
    global_weight: float = 0.35,
) -> List[float]:
    """
    Combines full-frame context score and max local spatial tile score:
        score[t] = global_weight * global[t] + (1 - global_weight) * max(tiles[t])
    """
    if len(global_scores) != len(tile_scores_per_frame):
        raise ValueError("Mismatched frame count between global and tile scores")
    combined: List[float] = []
    for g_score, tiles in zip(global_scores, tile_scores_per_frame):
        best_tile = max(tiles) if tiles else g_score
        combined.append(global_weight * float(g_score) + (1.0 - global_weight) * float(best_tile))
    return combined


def _letterbox_square(image: Any, size: int) -> Any:
    from PIL import Image, ImageOps

    w, h = image.size
    scale = size / max(w, h)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = image.resize((new_w, new_h), Image.Resampling.BICUBIC)
    pad_w = size - new_w
    pad_h = size - new_h
    padding = (pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2)
    return ImageOps.expand(resized, border=padding, fill=(122, 116, 104))


def _resolve_device(device_str: str) -> Any:
    import torch

    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _load_tokenizer() -> Any:
    from clip import SimpleTokenizer, download_bpe_vocab

    vocab_path = download_bpe_vocab("clip/bpe_simple_vocab_16e6.txt.gz")
    return SimpleTokenizer.from_vocab_file(str(vocab_path))


def index_videos(
    videos_dir: Path,
    out_dir: Path,
    model_name: str = "ViT-B/32",
    mode: str = "tiled",
    fps: float = 1.0,
    batch_size: int = 32,
    device_str: str = "auto",
    download_root: str = "~/.cache/clip",
) -> Dict[str, Any]:
    """
    Indexes all videos in `videos_dir` once and persists embeddings + metadata to `out_dir`.
    """
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import transforms

    from clip import build_eval_transform, load_pretrained_clip

    if mode not in ("baseline", "tiled"):
        raise ValueError(f"Unsupported mode '{mode}'. Use 'baseline' or 'tiled'.")

    t_start = time.perf_counter()
    device = _resolve_device(device_str)
    model, ckpt_path = load_pretrained_clip(
        model_name=model_name, download_root=download_root, device=device
    )
    res = model.visual.input_resolution

    baseline_tf = build_eval_transform(res)
    tensor_norm_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
        ]
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"

    all_records: List[Dict[str, Any]] = []
    for video_path in list_video_files(videos_dir):
        all_records.extend(sample_video_frames(video_path, frames_dir=frames_dir, fps=fps))

    views_per_frame = 1 if mode == "baseline" else 7
    all_embeddings: List[torch.Tensor] = []

    with torch.no_grad():
        pending_tensors: List[torch.Tensor] = []
        for rec in all_records:
            with Image.open(rec["frame_path"]) as img:
                rgb = img.convert("RGB")
                if mode == "baseline":
                    pending_tensors.append(baseline_tf(rgb))
                else:
                    w, h = rgb.size
                    global_view = tensor_norm_tf(_letterbox_square(rgb, res))
                    pending_tensors.append(global_view)
                    for box in compute_spatial_crops(w, h, rows=2, cols=3, overlap=0.15):
                        crop = rgb.crop(box)
                        tile_view = tensor_norm_tf(_letterbox_square(crop, res))
                        pending_tensors.append(tile_view)

            if len(pending_tensors) >= batch_size * views_per_frame:
                batch = torch.stack(pending_tensors, dim=0).to(device)
                feats = F.normalize(model.encode_image(batch), dim=-1).cpu()
                all_embeddings.append(feats)
                pending_tensors.clear()

        if pending_tensors:
            batch = torch.stack(pending_tensors, dim=0).to(device)
            feats = F.normalize(model.encode_image(batch), dim=-1).cpu()
            all_embeddings.append(feats)

    flat_embeddings = torch.cat(all_embeddings, dim=0)
    embeddings = flat_embeddings.view(len(all_records), views_per_frame, -1)

    elapsed_s = time.perf_counter() - t_start
    index_pt = out_dir / "index.pt"
    torch.save(
        {
            "model_name": model_name,
            "checkpoint_path": str(ckpt_path),
            "mode": mode,
            "fps": fps,
            "views_per_frame": views_per_frame,
            "embeddings": embeddings,
            "frames": all_records,
        },
        index_pt,
    )

    index_size_bytes = index_pt.stat().st_size
    meta = {
        "model_name": model_name,
        "checkpoint_file": ckpt_path.name,
        "mode": mode,
        "device": str(device),
        "fps": fps,
        "frames_processed": len(all_records),
        "views_per_frame": views_per_frame,
        "total_view_embeddings": len(all_records) * views_per_frame,
        "index_size_bytes": index_size_bytes,
        "indexing_time_s": round(elapsed_s, 3),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def search_index(
    index_dir: Path,
    queries_path: Path,
    out_path: Path,
    top_k: int = 5,
    global_weight: float = 0.35,
    device_str: str = "auto",
    download_root: str = "~/.cache/clip",
    contact_sheet_path: Optional[Path] = None,
    ranked_out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Searches a pre-built index on disk for each query in `queries_path`.
    Writes exact schema `[{'id','status','video_id','time_s','score'}]` to `out_path`.
    """
    import torch
    import torch.nn.functional as F

    from clip import load_pretrained_clip, tokenize

    index_pt = index_dir / "index.pt"
    if not index_pt.exists():
        raise FileNotFoundError(f"Index not found: {index_pt}")

    payload = torch.load(index_pt, map_location="cpu")
    model_name = payload["model_name"]
    mode = payload["mode"]
    embeddings = payload["embeddings"]  # [N_frames, V, D]
    frames = payload["frames"]

    queries = json.loads(queries_path.read_text(encoding="utf-8"))
    device = _resolve_device(device_str)
    model, _ = load_pretrained_clip(
        model_name=model_name, download_root=download_root, device=device
    )
    tokenizer = _load_tokenizer()

    prompts = [f"a photo of {q['text']}" for q in queries]
    t_query_start = time.perf_counter()
    with torch.no_grad():
        tokens = tokenize(prompts, context_length=model.context_length, tokenizer=tokenizer).to(
            device
        )
        txt_feats = F.normalize(model.encode_text(tokens), dim=-1).cpu()  # [Q, D]

        # Cosine similarities: [Q, N_frames, V]
        sims = torch.einsum("qd,nvd->qnv", txt_feats, embeddings)

    query_elapsed_ms = (time.perf_counter() - t_query_start) * 1000.0
    answers: List[Dict[str, Any]] = []
    ranked_evidence: Dict[str, List[Dict[str, Any]]] = {}

    for qi, q in enumerate(queries):
        q_sims = sims[qi]  # [N_frames, V]
        if mode == "baseline" or q_sims.shape[1] == 1:
            frame_scores = q_sims[:, 0].tolist()
        else:
            global_s = q_sims[:, 0].tolist()
            tile_s = q_sims[:, 1:].tolist()
            frame_scores = score_frame_views(global_s, tile_s, global_weight=global_weight)

        ranked_idx = sorted(
            range(len(frame_scores)),
            key=lambda idx: frame_scores[idx],
            reverse=True,
        )
        best_idx = ranked_idx[0]
        best_frame = frames[best_idx]
        answers.append(
            {
                "id": q["id"],
                "status": "FOUND",
                "video_id": best_frame["video_id"],
                "time_s": best_frame["time_s"],
                "score": round(float(frame_scores[best_idx]), 4),
            }
        )
        ranked_evidence[q["id"]] = [
            {
                "rank": r + 1,
                "video_id": frames[idx]["video_id"],
                "time_s": frames[idx]["time_s"],
                "score": round(float(frame_scores[idx]), 4),
                "frame_path": frames[idx]["frame_path"],
            }
            for r, idx in enumerate(ranked_idx[:top_k])
        ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(answers, indent=2), encoding="utf-8")

    if ranked_out_path is not None:
        ranked_out_path.parent.mkdir(parents=True, exist_ok=True)
        ranked_out_path.write_text(json.dumps(ranked_evidence, indent=2), encoding="utf-8")

    if contact_sheet_path is not None:
        frame_lookup = {
            (f["video_id"], f["time_s"]): f["frame_path"] for f in frames
        }
        build_contact_sheet(answers, frame_lookup, contact_sheet_path)

    return {
        "queries_count": len(queries),
        "warm_query_total_ms": round(query_elapsed_ms, 2),
        "warm_query_ms_per_query": round(query_elapsed_ms / max(len(queries), 1), 2),
        "mode": mode,
        "model_name": model_name,
    }


def build_contact_sheet(
    answers: Sequence[Dict[str, Any]],
    frame_lookup: Dict[Tuple[str, float], str],
    out_path: Path,
    cols: int = 4,
    thumb_w: int = 384,
    thumb_h: int = 216,
) -> Path:
    """
    Renders a single contact sheet image with one labeled thumbnail per query.
    Uses PIL if installed, otherwise uses ffmpeg's tile filter.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image, ImageDraw

        rows = max(1, math.ceil(len(answers) / cols))
        sheet = Image.new("RGB", (cols * thumb_w, rows * thumb_h), (18, 20, 24))
        draw = ImageDraw.Draw(sheet)
        for i, ans in enumerate(answers):
            r, c = divmod(i, cols)
            x0, y0 = c * thumb_w, r * thumb_h
            fpath = frame_lookup.get((ans["video_id"], ans["time_s"]))
            if fpath and Path(fpath).exists():
                with Image.open(fpath) as im:
                    thumb = im.convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.BILINEAR)
                sheet.paste(thumb, (x0, y0))
            label = f"{ans['id']} | {ans['video_id']} @ {ans['time_s']}s | {ans['score']}"
            draw.rectangle([x0, y0, x0 + thumb_w, y0 + 22], fill=(0, 0, 0))
            draw.text((x0 + 6, y0 + 5), label, fill=(255, 255, 255))
        sheet.save(out_path)
        return out_path
    except ImportError:
        paths = [
            frame_lookup[(a["video_id"], a["time_s"])]
            for a in answers
            if (a["video_id"], a["time_s"]) in frame_lookup
        ]
        if not paths:
            raise RuntimeError("No frames available to render contact sheet")
        rows = max(1, math.ceil(len(paths) / cols))
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
        for p in paths:
            cmd.extend(["-i", p])
        inputs = "".join(f"[{i}:v]scale={thumb_w}:{thumb_h}[v{i}];" for i in range(len(paths)))
        concat = "".join(f"[v{i}]" for i in range(len(paths)))
        filt = f"{inputs}{concat}concat=n={len(paths)}:v=1:a=0,tile={cols}x{rows}"
        cmd.extend(["-filter_complex", filt, str(out_path)])
        subprocess.run(cmd, check=True)
        return out_path


def compare_evidence_rankings(
    baseline_ranked_path: Path,
    improved_ranked_path: Path,
    out_md_path: Path,
    baseline_meta_path: Optional[Path] = None,
    improved_meta_path: Optional[Path] = None,
    earlier_ids: Sequence[str] = ("Q01", "Q02", "Q03", "Q04", "Q05"),
) -> str:
    """
    Compares top-K ranked evidence frames before (Checkpoint 1 baseline) and after
    (Checkpoint 2 spatial tiling) on the exact same queries, plus time/memory cost.
    """
    base = json.loads(baseline_ranked_path.read_text(encoding="utf-8"))
    imp = json.loads(improved_ranked_path.read_text(encoding="utf-8"))
    earlier_set = set(earlier_ids)

    lines = [
        "# Before vs. After Ranked Evidence Comparison",
        "",
        "| Query | Group | Baseline Top-1 | Score | Improved Top-1 | Score | Top-1 Changed |",
        "|---|---|---|---|---|---|---|",
    ]
    for qid in base:
        b0 = base[qid][0]
        i0 = imp[qid][0]
        group = "Earlier" if qid in earlier_set else "New"
        changed = "Yes" if (b0["video_id"], b0["time_s"]) != (i0["video_id"], i0["time_s"]) else "No"
        lines.append(
            f"| {qid} | {group} | {b0['video_id']} @ {b0['time_s']}s | {b0['score']:.4f} "
            f"| {i0['video_id']} @ {i0['time_s']}s | {i0['score']:.4f} | {changed} |"
        )

    lines.extend(["", "## Ranked Top-K Evidence Frames (Before vs. After)", ""])
    for qid in base:
        b_list = ", ".join(
            f"#{r['rank']} {r['video_id']}@{r['time_s']}s ({r['score']:.4f})"
            for r in base[qid]
        )
        i_list = ", ".join(
            f"#{r['rank']} {r['video_id']}@{r['time_s']}s ({r['score']:.4f})"
            for r in imp[qid]
        )
        lines.append(f"- **{qid}**")
        lines.append(f"  - Baseline: {b_list}")
        lines.append(f"  - Improved: {i_list}")

    if baseline_meta_path and improved_meta_path and baseline_meta_path.exists() and improved_meta_path.exists():
        b_meta = json.loads(baseline_meta_path.read_text(encoding="utf-8"))
        i_meta = json.loads(improved_meta_path.read_text(encoding="utf-8"))
        b_mb = b_meta["index_size_bytes"] / (1024 * 1024)
        i_mb = i_meta["index_size_bytes"] / (1024 * 1024)
        lines.extend(
            [
                "",
                "## Time & Memory Cost",
                "",
                "| Metric | Baseline | Improved |",
                "|---|---|---|",
                f"| Frames processed | {b_meta['frames_processed']} | {i_meta['frames_processed']} |",
                f"| Views per frame | {b_meta['views_per_frame']} | {i_meta['views_per_frame']} |",
                f"| Total view embeddings | {b_meta['total_view_embeddings']} | {i_meta['total_view_embeddings']} |",
                f"| Index size (MB) | {b_mb:.2f} | {i_mb:.2f} |",
                f"| Indexing time (s) | {b_meta['indexing_time_s']} | {i_meta['indexing_time_s']} |",
            ]
        )

    text = "\n".join(lines) + "\n"
    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    out_md_path.write_text(text, encoding="utf-8")
    return text

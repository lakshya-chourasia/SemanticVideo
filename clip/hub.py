"""
Checkpoint serialization and pre-trained model hub utilities for CLIP.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import urllib.request
import torch

from .model import CLIP, CLIPTextEncoder, MODEL_CONFIGS, build_clip, build_clip_text_encoder


# Standard public checkpoint URLs corresponding to Section 2.4 models
PRETRAINED_URLS: Dict[str, str] = {
    "RN50": "https://openaipublic.azureedge.net/clip/models/afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762/RN50.pt",
    "RN101": "https://openaipublic.azureedge.net/clip/models/8fa8567bab74a42d41c5915025a8e4538c3bdbe8804a470a72f30b0d94fab599/RN101.pt",
    "RN50x4": "https://openaipublic.azureedge.net/clip/models/7e526bd135e493cef0776de27d5f42653e6b4c8bf9e0f653bb11773263205fdd/RN50x4.pt",
    "RN50x16": "https://openaipublic.azureedge.net/clip/models/52378b407f34354e150460fe41077663dd5b39c54cd0bfd2b27167a4a06ec9aa/RN50x16.pt",
    "RN50x64": "https://openaipublic.azureedge.net/clip/models/be1cfb55d75a9666199fb2206c106743da0f6468c9d327f710d15433a1509e8d/RN50x64.pt",
    "ViT-B/32": "https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt",
    "ViT-B/16": "https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt",
    "ViT-L/14": "https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt",
    "ViT-L/14@336px": "https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt",
}


def available_models() -> List[str]:
    return list(MODEL_CONFIGS.keys())


def save_checkpoint(model: CLIP, model_name: str, path: str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_name": model_name, "model_state_dict": model.state_dict()}, out)
    return out


def load_checkpoint(
    path: str,
    model_name: Optional[str] = None,
    device: torch.device = torch.device("cpu"),
) -> Tuple[CLIP, str]:
    payload = torch.load(path, map_location=device)
    resolved_name = model_name or payload.get("model_name", "ViT-B/32")
    model = build_clip(resolved_name).to(device)
    state = payload.get("model_state_dict", payload)
    model.load_state_dict(state)
    return model, resolved_name


def download_pretrained_weights(
    model_name: str,
    download_root: str = "~/.cache/clip",
) -> Path:
    if model_name not in PRETRAINED_URLS:
        raise ValueError(f"Unknown model {model_name}. Available: {available_models()}")
    url = PRETRAINED_URLS[model_name]
    root = Path(download_root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    target = root / Path(url).name
    if not target.exists():
        urllib.request.urlretrieve(url, target)
    return target


def load_pretrained_clip(
    model_name: str = "ViT-B/32",
    download_root: str = "~/.cache/clip",
    device: torch.device = torch.device("cpu"),
) -> Tuple[CLIP, Path]:
    """
    Downloads (if needed) and loads an official pre-trained CLIP checkpoint
    into `build_clip(model_name)` in float32 precision.
    """
    ckpt_path = download_pretrained_weights(model_name, download_root=download_root)
    try:
        jit_model = torch.jit.load(str(ckpt_path), map_location="cpu")
        raw_state = jit_model.state_dict()
    except RuntimeError:
        payload = torch.load(str(ckpt_path), map_location="cpu")
        raw_state = payload.get("model_state_dict", payload)

    model = build_clip(model_name)
    target_state = model.state_dict()
    filtered_state = {
        k: v.float() if v.is_floating_point() else v
        for k, v in raw_state.items()
        if k in target_state
    }
    model.load_state_dict(filtered_state, strict=True)
    model = model.to(device).eval()
    return model, ckpt_path


def load_pretrained_text_encoder(
    model_name: str = "ViT-B/32",
    download_root: str = "~/.cache/clip",
    device: torch.device = torch.device("cpu"),
) -> Tuple[CLIPTextEncoder, Path]:
    """
    Loads only the CLIP text-encoder parameters for repeated search without
    instantiating or copying vision-tower weights into device memory.
    Caches a compact text-only state dict alongside the full checkpoint.
    """
    ckpt_path = download_pretrained_weights(model_name, download_root=download_root)
    text_cache_path = ckpt_path.with_name(f"{ckpt_path.stem}_text_only.pt")
    model = build_clip_text_encoder(model_name)
    target_keys = set(model.state_dict().keys())

    if text_cache_path.exists():
        filtered_state = torch.load(str(text_cache_path), map_location="cpu")
    else:
        try:
            jit_model = torch.jit.load(str(ckpt_path), map_location="cpu")
            raw_state = jit_model.state_dict()
        except RuntimeError:
            payload = torch.load(str(ckpt_path), map_location="cpu")
            raw_state = payload.get("model_state_dict", payload)

        filtered_state = {
            k: v.float() if v.is_floating_point() else v
            for k, v in raw_state.items()
            if k in target_keys
        }
        torch.save(filtered_state, str(text_cache_path))

    model.load_state_dict(filtered_state, strict=True)
    model = model.to(device).eval()
    return model, text_cache_path



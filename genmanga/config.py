# genmanga/config.py
from dataclasses import dataclass, field, asdict
from typing import List, Tuple
import json
import os
import random

import numpy as np


@dataclass
class PrepConfig:
    target_short_side: int = 768
    pre_blur_sigma: float = 0.6
    unsharp_radius: float = 1.0
    unsharp_percent: int = 60
    unsharp_threshold: int = 3
    autocontrast_cutoff: float = 1.0
    dhash_size: int = 8
    dup_hamming_threshold: int = 6
    dup_min_corr: float = 0.95
    min_short_side: int = 384
    pca_variance: float = 0.95
    hist_bins: int = 16
    iqr_k: float = 1.5
    val_ratio: float = 0.10
    seed: int = 42


@dataclass
class TrainConfig:
    base_model: str = "cagliostrolab/animagine-xl-3.0"
    vae_model: str = "madebyollin/sdxl-vae-fp16-fix"
    resolution: int = 768
    rank: int = 16
    alpha: int = 16
    dropout: float = 0.0
    target_modules: Tuple[str, ...] = ("to_q", "to_k", "to_v", "to_out.0")
    learning_rate: float = 1e-4
    lr_scheduler: str = "cosine"
    lr_warmup_steps: int = 100
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_weight_decay: float = 1e-2
    adam_epsilon: float = 1e-8
    use_8bit_adam: bool = True
    batch_size: int = 1
    grad_accum: int = 4
    max_train_steps: int = 2000
    checkpoint_every: int = 200
    val_every: int = 100
    max_grad_norm: float = 1.0
    snr_gamma: float = 5.0
    noise_offset: float = 0.0357
    hflip: bool = True
    random_crop: bool = True
    mixed_precision: str = "fp16"
    gradient_checkpointing: bool = True
    seed: int = 42


@dataclass
class GenConfig:
    base_model: str = "cagliostrolab/animagine-xl-3.0"
    vae_model: str = "madebyollin/sdxl-vae-fp16-fix"
    controlnet_pose: str = "thibaud/controlnet-openpose-sdxl-1.0"
    controlnet_canny: str = "diffusers/controlnet-canny-sdxl-1.0"
    detailer_lora: str = "Linaqruf/anime-detailer-xl-lora"
    style_lora_dir: str = ""
    char_lora_dir: str = ""
    combined_lora_dir: str = ""
    style_token: str = "gmstyle"
    char_token: str = "gmchar"
    w_style: float = 0.8
    w_char: float = 1.0
    w_detail: float = 0.6
    w_combined: float = 1.0
    detail_mode: str = "second_pass"
    detail_strength: float = 0.3
    gen_batch: int = 1
    text_encoders_on_cpu: bool = True
    controlnet_offload: bool = True
    cn_scale_pose: float = 0.85
    cn_scale_canny: float = 0.30
    cn_start: Tuple[float, float] = (0.0, 0.0)
    cn_end: Tuple[float, float] = (0.9, 0.4)
    canny_person_only: bool = True
    canny_blur: int = 7
    mask_dilate: float = 0.015
    canny_low: int = 80
    canny_high: int = 160
    steps: int = 30
    guidance: float = 6.0
    clip_skip: int = 2
    page_long_side: int = 1024
    pose_fallback: str = "mediapipe"
    gen_area: int = 1024 * 1024
    min_gen_side: int = 512
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    negative_prompt: str = (
        "lowres, bad anatomy, bad hands, extra digits, fewer digits, cropped, "
        "worst quality, low quality, jpeg artifacts, signature, watermark, blurry, noise"
    )


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def save_config(cfg, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)


def _sha256(path, limit=None):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:limit] if limit else h.hexdigest()


def environment_info(cfg=None):
    import platform
    import sys
    from importlib import metadata
    info = dict(python=sys.version.split()[0], platform=platform.platform(), packages={})
    for pkg in ("torch", "diffusers", "transformers", "peft", "accelerate", "controlnet-aux", "mediapipe", "numpy",
                "opencv-contrib-python", "scikit-image", "scikit-learn", "scipy", "torchmetrics", "lpips", "timm"):
        try:
            info["packages"][pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    try:
        import torch
        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 1) if torch.cuda.is_available() else None
    except ImportError:
        pass
    if cfg is not None:
        info["config"] = asdict(cfg)
        loras = {}
        for k, v in asdict(cfg).items():
            if k.endswith("_lora_dir") and v and os.path.isdir(v):
                for f in sorted(os.listdir(v)):
                    if f.endswith(".safetensors"):
                        loras[f"{k}/{f}"] = _sha256(os.path.join(v, f), 16)
        info["lora_sha256"] = loras
    return info


def save_environment(path, cfg=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(environment_info(cfg), f, indent=2, default=str)

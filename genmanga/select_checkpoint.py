# genmanga/select_checkpoint.py
import argparse
import json
import os
import re

import numpy as np
import pandas as pd
from PIL import Image

from .config import GenConfig


def list_checkpoints(lora_root):
    out = []
    for d in os.listdir(lora_root):
        m = re.fullmatch(r"checkpoint-(\d+)", d)
        if m:
            out.append((int(m.group(1)), os.path.join(lora_root, d)))
    out.sort()
    if os.path.isdir(os.path.join(lora_root, "final")):
        last = out[-1][0] if out else 0
        cfg_path = os.path.join(lora_root, "train_config.json")
        steps = json.load(open(cfg_path, encoding="utf-8"))["max_train_steps"] if os.path.exists(cfg_path) else last + 1
        if steps != last:
            out.append((steps, os.path.join(lora_root, "final")))
    return out


def zscore(x):
    x = np.asarray(x, dtype=float)
    s = x.std()
    return (x - x.mean()) / s if s > 0 else np.zeros_like(x)


def select(lora_root, ref_dir, token, probe_prompts, cfg: GenConfig, embedder, seeds=(0, 1), size=(1024, 1024),
           w_identity=0.5, w_prompt=0.5, device=None, out_csv=None):
    import torch
    from diffusers import AutoencoderKL, StableDiffusionXLPipeline
    if min(size) < cfg.min_gen_side:
        raise ValueError(f"ukuran {size} di bawah min_gen_side={cfg.min_gen_side}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device == "cuda" else torch.float32
    vae = AutoencoderKL.from_pretrained(cfg.vae_model, torch_dtype=dtype)
    pipe = StableDiffusionXLPipeline.from_pretrained(cfg.base_model, vae=vae, torch_dtype=dtype,
                                                     add_watermarker=False).to(device)
    pipe.set_progress_bar_config(disable=True)
    refs = [Image.open(os.path.join(ref_dir, f)).convert("RGB") for f in sorted(os.listdir(ref_dir)) if f.endswith(".png")]
    ref_emb = embedder.dino_image(refs)
    centroid = ref_emb.mean(0) / np.linalg.norm(ref_emb.mean(0))
    text_emb = embedder.clip_text(list(probe_prompts))
    rows = []
    for step, path in list_checkpoints(lora_root):
        pipe.load_lora_weights(path, adapter_name="probe")
        imgs, pidx = [], []
        for k, p in enumerate(probe_prompts):
            gens = [torch.Generator(device="cpu").manual_seed(s) for s in seeds]
            out = pipe(prompt=f"{token}, {p}", negative_prompt=cfg.negative_prompt, num_inference_steps=cfg.steps,
                       guidance_scale=cfg.guidance, clip_skip=cfg.clip_skip, width=size[0], height=size[1],
                       generator=gens, num_images_per_prompt=len(seeds)).images
            imgs += out
            pidx += [k] * len(out)
        pipe.delete_adapters("probe")
        ie = embedder.dino_image(imgs)
        ce = embedder.clip_image(imgs)
        identity = float((ie @ centroid).mean())
        prompt = float(np.mean([100 * max(0.0, ce[i] @ text_emb[pidx[i]]) for i in range(len(imgs))]))
        diversity = float(1 - np.mean([ie[i] @ ie[j] for i in range(len(ie)) for j in range(i + 1, len(ie))])) if len(ie) > 1 else 0.0
        rows.append(dict(step=step, path=path, identity_dino=identity, clip_score=prompt, diversity=diversity))
    df = pd.DataFrame(rows)
    df["score"] = w_identity * zscore(df.identity_dino) + w_prompt * zscore(df.clip_score)
    best = df.loc[df.score.idxmax()]
    if out_csv:
        df.to_csv(out_csv, index=False)
    del pipe
    if device == "cuda":
        torch.cuda.empty_cache()
    return df, dict(best_step=int(best.step), best_path=best.path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora_root", required=True)
    ap.add_argument("--ref_dir", required=True)
    ap.add_argument("--token", required=True)
    ap.add_argument("--prompts", required=True)
    a = ap.parse_args()
    from .evaluate import Embedder
    prompts = [l.strip() for l in open(a.prompts, encoding="utf-8") if l.strip()]
    df, best = select(a.lora_root, a.ref_dir, a.token, prompts, GenConfig(), Embedder(),
                      out_csv=os.path.join(a.lora_root, "checkpoint_selection.csv"))
    print(df.to_string())
    print(best)


if __name__ == "__main__":
    main()

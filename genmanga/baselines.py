# genmanga/baselines.py
import gc
import json
import os
import time
import traceback

import pandas as pd
from PIL import Image

from .config import GenConfig
from .generate import LAYOUTS, build_prompt, config_fingerprint, panel_size, size_matches

BASELINES = {
    "sota_t2i_adapter": dict(kind="t2i", adapter="TencentARC/t2i-adapter-openpose-sdxl-1.0", scale=0.9,
                             label="T2I-Adapter (OpenPose)"),
    "sota_ip_adapter": dict(kind="ip", repo="h94/IP-Adapter", subfolder="sdxl_models",
                            weight="ip-adapter-plus_sdxl_vit-h.safetensors", encoder="models/image_encoder", scale=0.6,
                            pose_scale=0.85, label="ControlNet Pose + IP-Adapter Plus (karakter dari gambar)"),
    "sota_animagine4": dict(kind="cn", base="cagliostrolab/animagine-xl-4.0", pose_scale=0.85,
                            label="Animagine XL 4.0 + ControlNet Pose"),
}

NO_LORA = dict(pose=True, canny=False, style=False, char=False, detail=False)


def _reusable(path, size, fp):
    side = path[:-4] + ".json"
    if not (os.path.exists(path) and os.path.exists(side)):
        return False
    try:
        with open(side, encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return False
    return meta.get("fingerprint") == fp and size_matches(meta, size)


def _free():
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass


def _load(name, spec, cfg, device, dtype):
    import torch
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(cfg.vae_model, torch_dtype=dtype)
    if spec["kind"] == "t2i":
        from diffusers import StableDiffusionXLAdapterPipeline, T2IAdapter
        adapter = T2IAdapter.from_pretrained(spec["adapter"], torch_dtype=dtype)
        pipe = StableDiffusionXLAdapterPipeline.from_pretrained(cfg.base_model, vae=vae, adapter=adapter,
                                                                torch_dtype=dtype, add_watermarker=False)
    else:
        from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline
        cn = ControlNetModel.from_pretrained(cfg.controlnet_pose, torch_dtype=dtype)
        base = spec.get("base", cfg.base_model)
        extra = {}
        if spec["kind"] == "ip":
            from transformers import CLIPVisionModelWithProjection
            extra["image_encoder"] = CLIPVisionModelWithProjection.from_pretrained(
                spec["repo"], subfolder=spec["encoder"], torch_dtype=dtype)
        pipe = StableDiffusionXLControlNetPipeline.from_pretrained(base, vae=vae, controlnet=cn, torch_dtype=dtype,
                                                                   add_watermarker=False, **extra)
        if spec["kind"] == "ip":
            pipe.load_ip_adapter(spec["repo"], subfolder=spec["subfolder"], weight_name=spec["weight"],
                                 image_encoder_folder=None)
            pipe.set_ip_adapter_scale(spec["scale"])
    pipe.set_progress_bar_config(disable=True)
    if device == "cuda":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    return pipe


def run(cases_json, gen_dir, cfg: GenConfig, names=None, char_ref_image=None, device=None, verbose=True):
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device == "cuda" else torch.float32
    names = names or list(BASELINES)
    fp = config_fingerprint(cfg)
    cases = json.load(open(cases_json, encoding="utf-8"))
    cdir = os.path.join(gen_dir, "_controls")
    gen_csv = os.path.join(gen_dir, "generations.csv")
    old = pd.read_csv(gen_csv) if os.path.exists(gen_csv) else pd.DataFrame()
    report = {}
    for name in names:
        spec = BASELINES[name]
        vdir = os.path.join(gen_dir, name)
        os.makedirs(vdir, exist_ok=True)
        rows, pipe, t0, made = [], None, time.time(), 0
        try:
            for case in cases:
                layout = LAYOUTS[len(case["panels"])]
                for k, (pnl, box) in enumerate(zip(case["panels"], layout)):
                    stem_c = f"{case['id']}_p{k}"
                    pose_path = os.path.join(cdir, f"{stem_c}_pose.png")
                    if not os.path.exists(pose_path):
                        raise FileNotFoundError(f"{pose_path} belum ada: jalankan run_cases dulu")
                    size = panel_size(cfg, box)
                    pose = Image.open(pose_path).convert("RGB")
                    if min(pose.size) < cfg.min_gen_side:
                        raise ValueError(f"{pose_path} berukuran {pose.size}, lebih kecil dari min_gen_side: jalankan ulang run_cases")
                    pose = pose.resize(size)
                    prompt = build_prompt(pnl["description"], box, cfg, NO_LORA, False)
                    for seed in cfg.seeds:
                        path = os.path.join(vdir, f"{stem_c}_s{seed}.png")
                        meta = dict(variant=name, seed=seed, prompt=prompt, size=size, baseline=spec["label"],
                                    fingerprint=fp)
                        if not _reusable(path, size, fp):
                            if pipe is None:
                                pipe = _load(name, spec, cfg, device, dtype)
                            t = time.time()
                            g = torch.Generator(device="cpu").manual_seed(seed)
                            common = dict(prompt=prompt, negative_prompt=cfg.negative_prompt, num_inference_steps=cfg.steps,
                                          guidance_scale=cfg.guidance, clip_skip=cfg.clip_skip, width=size[0], height=size[1], generator=g)
                            if spec["kind"] == "t2i":
                                img = pipe(image=pose, adapter_conditioning_scale=spec["scale"], **common).images[0]
                            elif spec["kind"] == "ip":
                                img = pipe(image=pose, controlnet_conditioning_scale=spec["pose_scale"],
                                           ip_adapter_image=Image.open(char_ref_image).convert("RGB"), **common).images[0]
                            else:
                                img = pipe(image=pose, controlnet_conditioning_scale=spec["pose_scale"], **common).images[0]
                            img.save(path)
                            meta["gen_seconds"] = round(time.time() - t, 2)
                            json.dump(meta, open(path[:-4] + ".json", "w", encoding="utf-8"))
                            made += 1
                        else:
                            meta = json.load(open(path[:-4] + ".json", encoding="utf-8"))
                        rows.append(dict(case=case["id"], panel=k, seed=seed, variant=name, image=path,
                                         reference=os.path.join(cdir, f"{stem_c}_ref.png"),
                                         canny=os.path.join(cdir, f"{stem_c}_canny.png"),
                                         prompt=prompt, description=pnl["description"], meta=json.dumps(meta)))
                    if verbose:
                        print(f"{name} {case['id']} panel {k} selesai | {made} gambar baru, "
                              f"{(time.time() - t0) / 60:.1f} mnt", flush=True)
            report[name] = f"OK ({len(rows)} gambar)"
            old = pd.concat([old[old.variant != name] if len(old) else old, pd.DataFrame(rows)], ignore_index=True)
            old.to_csv(gen_csv, index=False)
        except Exception as e:
            report[name] = f"GAGAL: {type(e).__name__}: {str(e)[:200]}"
            if verbose:
                traceback.print_exc()
        finally:
            del pipe
            _free()
    return report

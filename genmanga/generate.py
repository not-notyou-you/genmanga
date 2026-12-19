# genmanga/generate.py
import argparse
import csv
import json
import math
import os
import textwrap
from dataclasses import asdict

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import GenConfig, save_config

LAYOUTS = {
    1: [(0, 0, 1, 1)],
    2: [(0, 0, 1, 0.5), (0, 0.5, 1, 0.5)],
    3: [(0, 0, 0.5, 0.5), (0.5, 0, 0.5, 0.5), (0, 0.5, 1, 0.5)],
    4: [(0, 0, 0.5, 0.5), (0.5, 0, 0.5, 0.5), (0, 0.5, 0.5, 0.5), (0.5, 0.5, 0.5, 0.5)],
    5: [(0, 0, 0.5, 1 / 3), (0.5, 0, 0.5, 1 / 3), (0, 1 / 3, 1, 1 / 3), (0, 2 / 3, 0.5, 1 / 3), (0.5, 2 / 3, 0.5, 1 / 3)],
    6: [(c * 0.5, r / 3, 0.5, 1 / 3) for r in range(3) for c in range(2)],
}

VARIANTS = {
    "base":            dict(pose=False, canny=False, style=False, char=False, detail=False),
    "base_cn":         dict(pose=True,  canny=True,  style=False, char=False, detail=False),
    "full_no_cn":      dict(pose=False, canny=False, style=True,  char=True,  detail=True),
    "full_no_pose":    dict(pose=False, canny=True,  style=True,  char=True,  detail=True),
    "full_no_canny":   dict(pose=True,  canny=False, style=True,  char=True,  detail=True),
    "full_no_style":   dict(pose=True,  canny=True,  style=False, char=True,  detail=True),
    "full_no_char":    dict(pose=True,  canny=True,  style=True,  char=False, detail=True),
    "full_no_detail":  dict(pose=True,  canny=True,  style=True,  char=True,  detail=False),
    "full":            dict(pose=True,  canny=True,  style=True,  char=True,  detail=True),
}


def page_size(cfg, ratio=1.4142):
    w = int(cfg.page_long_side / ratio) // 8 * 8
    return w, cfg.page_long_side


def gen_size(aspect, area=1024 * 1024, mult=64):
    h = (area / aspect) ** 0.5
    w = h * aspect
    return int(round(w / mult) * mult), int(round(h / mult) * mult)


def camera_tag(w, h, page_aspect=1 / 1.4142):
    area = w * h
    aspect = (w / h) * page_aspect
    if area >= 0.45 or aspect >= 1.6:
        return "wide shot"
    if aspect <= 0.8:
        return "full body"
    if area <= 0.17:
        return "close-up"
    return "medium shot"


def build_prompt(desc, box, cfg, v, monochrome):
    _, _, w, h = box
    pw, ph = page_size(cfg)
    parts = []
    if v["char"]:
        parts.append(cfg.char_token)
    if v["style"]:
        parts.append(cfg.style_token)
    parts.append(desc.strip().rstrip("."))
    parts.append(camera_tag(w, h, pw / ph))
    parts.append("manga panel, clean lineart")
    parts.append("monochrome, greyscale, screentone" if monochrome else "anime coloring")
    parts.append("masterpiece, best quality")
    return ", ".join(parts)


def cover_resize(img, size):
    tw, th = size
    s = max(tw / img.width, th / img.height)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    l, t = (img.width - tw) // 2, (img.height - th) // 2
    return img.crop((l, t, l + tw, t + th))


class ControlExtractor:
    def __init__(self, cfg: GenConfig, pose_detector=None):
        if pose_detector is None:
            from controlnet_aux import OpenposeDetector
            pose_detector = OpenposeDetector.from_pretrained("lllyasviel/Annotators")
        self.openpose = pose_detector
        self.cfg = cfg
        self.cache = {}
        self.masks = {}

    def person_mask(self, ref):
        import cv2
        a = np.asarray(ref)
        h, w = a.shape[:2]
        try:
            import mediapipe as mp
            with mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1, enable_segmentation=True,
                                        min_detection_confidence=0.3) as det:
                r = det.process(a)
        except Exception:
            return None
        if r.pose_landmarks is None or r.segmentation_mask is None:
            return None
        m = (r.segmentation_mask > 0.5).astype(np.uint8)
        diag = float(np.hypot(h, w))
        pts = {i: (int(l.x * w), int(l.y * h)) for i, l in enumerate(r.pose_landmarks.landmark) if l.visibility > 0.5}
        thick = max(2, int(diag * 0.012))
        for i, j in mp.solutions.pose.POSE_CONNECTIONS:
            if i in pts and j in pts:
                cv2.line(m, pts[i], pts[j], 1, thick)
        k = max(3, int(diag * self.cfg.mask_dilate)) | 1
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        return m

    def __call__(self, ref_path, size):
        key = (ref_path, tuple(size))
        self.last_key = key
        if key in self.cache:
            return self.cache[key]
        import cv2
        ref = cover_resize(Image.open(ref_path).convert("RGB"), size)
        pose = self.openpose(ref, detect_resolution=512, image_resolution=max(size), include_hand=True, include_face=True)
        pose = cover_resize(pose.convert("RGB"), size)
        g = cv2.cvtColor(np.asarray(ref), cv2.COLOR_RGB2GRAY)
        if self.cfg.canny_blur > 1:
            k = self.cfg.canny_blur | 1
            g = cv2.bilateralFilter(g, k, 75, 75)
            g = cv2.GaussianBlur(g, (k, k), 0)
        edges = cv2.Canny(g, self.cfg.canny_low, self.cfg.canny_high)
        mask = self.person_mask(ref) if self.cfg.canny_person_only else None
        if mask is not None:
            edges = edges * mask
        canny = Image.fromarray(edges).convert("RGB")
        self.masks[key] = Image.fromarray((mask if mask is not None else np.ones(g.shape, np.uint8)) * 255)
        self.cache[key] = (ref, pose, canny)
        return self.cache[key]


class GenMangaPipeline:
    def __init__(self, cfg: GenConfig, device=None, pose_detector=None):
        import torch
        from diffusers import (AutoencoderKL, ControlNetModel, StableDiffusionXLControlNetPipeline,
                               StableDiffusionXLImg2ImgPipeline, StableDiffusionXLPipeline)
        self.torch = torch
        self.cfg = cfg
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        from diffusers.pipelines.controlnet.multicontrolnet import MultiControlNetModel
        self.Multi = MultiControlNetModel
        vae = AutoencoderKL.from_pretrained(cfg.vae_model, torch_dtype=self.dtype)
        cn_pose = ControlNetModel.from_pretrained(cfg.controlnet_pose, torch_dtype=self.dtype)
        cn_canny = ControlNetModel.from_pretrained(cfg.controlnet_canny, torch_dtype=self.dtype)
        self.cn_models = [cn_pose, cn_canny]
        self.cn = StableDiffusionXLControlNetPipeline.from_pretrained(
            cfg.base_model, vae=vae, controlnet=[cn_pose, cn_canny], torch_dtype=self.dtype, add_watermarker=False)
        self.cn_all = self.cn.controlnet
        self.offload_cn = self.device == "cuda" and cfg.controlnet_offload
        self.te_device = "cpu" if self.device == "cuda" and cfg.text_encoders_on_cpu else self.device
        te_dtype = torch.float32 if self.te_device == "cpu" else self.dtype
        self.cn.text_encoder.to(self.te_device, te_dtype)
        self.cn.text_encoder_2.to(self.te_device, te_dtype)
        self.cn.unet.to(self.device)
        self.cn.vae.to(self.device)
        for m in self.cn_models:
            m.to("cpu" if self.offload_cn else self.device)
        comps = {k: v for k, v in self.cn.components.items() if k != "controlnet"}
        comps["text_encoder"] = None
        comps["text_encoder_2"] = None
        self.gen = StableDiffusionXLControlNetPipeline(**comps, controlnet=self.cn_all, add_watermarker=False)
        self.plain = StableDiffusionXLPipeline(**comps, add_watermarker=False)
        self.refine = StableDiffusionXLImg2ImgPipeline(**comps, add_watermarker=False, requires_aesthetics_score=False)
        for p in (self.cn, self.gen, self.plain, self.refine):
            p.set_progress_bar_config(disable=True)
        if self.device == "cuda":
            torch.cuda.empty_cache()
        self.adapters = {}
        for name, path, w in (("style", cfg.style_lora_dir, cfg.w_style), ("char", cfg.char_lora_dir, cfg.w_char),
                              ("detail", cfg.detailer_lora, cfg.w_detail)):
            if path:
                self.cn.load_lora_weights(path, adapter_name=name)
                self.adapters[name] = w
        self.extractor = ControlExtractor(cfg, pose_detector)

    def _embed(self, prompt, n):
        with self.torch.no_grad():
            pe, npe, ppe, nppe = self.cn.encode_prompt(
                prompt=prompt, device=self.te_device, num_images_per_prompt=n, do_classifier_free_guidance=True,
                negative_prompt=self.cfg.negative_prompt, clip_skip=self.cfg.clip_skip)
        cast = lambda t: t.to(self.device, self.dtype)
        return dict(prompt_embeds=cast(pe), negative_prompt_embeds=cast(npe),
                    pooled_prompt_embeds=cast(ppe), negative_pooled_prompt_embeds=cast(nppe))

    def _decode(self, latents):
        vae = self.cn.vae
        upcast = vae.dtype == self.torch.float16 and vae.config.force_upcast
        if upcast:
            vae.to(dtype=self.torch.float32)
        lat = latents.to(device=self.device, dtype=vae.dtype)
        mean = getattr(vae.config, "latents_mean", None)
        std = getattr(vae.config, "latents_std", None)
        if mean is not None and std is not None:
            mean = self.torch.tensor(mean).view(1, -1, 1, 1).to(lat)
            std = self.torch.tensor(std).view(1, -1, 1, 1).to(lat)
            lat = lat * std / vae.config.scaling_factor + mean
        else:
            lat = lat / vae.config.scaling_factor
        with self.torch.no_grad():
            img = vae.decode(lat, return_dict=False)[0]
        if upcast:
            vae.to(dtype=self.torch.float16)
        return self.cn.image_processor.postprocess(img, output_type="pil")

    def _set_adapters(self, names):
        names = [n for n in names if n in self.adapters]
        if names:
            self.cn.enable_lora()
            self.cn.set_adapters(names, adapter_weights=[self.adapters[n] for n in names])
        else:
            self.cn.disable_lora()
        return names

    def panels(self, desc, ref_path, box, seeds, variant, monochrome=False):
        c = self.cfg
        v = VARIANTS[variant]
        pw, ph = page_size(c)
        size = gen_size((box[2] * pw) / (box[3] * ph))
        prompt = build_prompt(desc, box, c, v, monochrome)
        ref, pose, canny = self.extractor(ref_path, size)
        joint_detail = v["detail"] and c.detail_mode == "joint"
        second_pass = v["detail"] and c.detail_mode == "second_pass" and "detail" in self.adapters
        base_names = [n for n in ("style", "char") if v[n]] + (["detail"] if joint_detail else [])
        use = []
        if v["pose"]:
            use.append((0, pose, c.cn_scale_pose))
        if v["canny"]:
            use.append((1, canny, c.cn_scale_canny))
        if self.device == "cuda":
            self.torch.cuda.reset_peak_memory_stats()
        step = max(1, c.gen_batch)
        chunks = [seeds[i:i + step] for i in range(0, len(seeds), step)]
        active = self._set_adapters(base_names)
        latents = []
        if use:
            for k, _, _ in use:
                self.cn_models[k].to(self.device)
            self.gen.controlnet = self.Multi([self.cn_models[k] for k, _, _ in use])
        try:
            for chunk in chunks:
                gens = [self.torch.Generator(device="cpu").manual_seed(s) for s in chunk]
                common = dict(**self._embed(prompt, len(chunk)), num_inference_steps=c.steps, guidance_scale=c.guidance,
                              width=size[0], height=size[1], generator=gens, output_type="latent")
                if use:
                    lat = self.gen(image=[u[1] for u in use], controlnet_conditioning_scale=[u[2] for u in use],
                                  control_guidance_start=[c.cn_start[u[0]] for u in use],
                                  control_guidance_end=[c.cn_end[u[0]] for u in use], **common).images
                else:
                    lat = self.plain(**common).images
                latents.append((chunk, lat))
        finally:
            self.gen.controlnet = self.cn_all
            if use and self.offload_cn:
                for k, _, _ in use:
                    self.cn_models[k].to("cpu")
            if self.device == "cuda":
                self.torch.cuda.empty_cache()
        out = []
        for chunk, lat in latents:
            imgs = self._decode(lat)
            act = list(active)
            if second_pass:
                self._set_adapters(base_names + ["detail"])
                gens = [self.torch.Generator(device="cpu").manual_seed(s + 10_000) for s in chunk]
                imgs = self.refine(**self._embed(prompt, len(imgs)), image=imgs, strength=c.detail_strength,
                                   num_inference_steps=max(c.steps, math.ceil(1 / c.detail_strength) + 1),
                                   guidance_scale=c.guidance, generator=gens).images
                self._set_adapters(base_names)
                act.append("detail(second_pass)")
            if self.device == "cuda":
                self.torch.cuda.empty_cache()
            peak = self.torch.cuda.max_memory_allocated() / 1024 ** 3 if self.device == "cuda" else 0.0
            for s, img in zip(chunk, imgs):
                out.append((s, img, dict(variant=variant, seed=s, prompt=prompt, size=size, adapters=act, box=box,
                                         cn_pose=c.cn_scale_pose if v["pose"] else 0.0,
                                         cn_canny=c.cn_scale_canny if v["canny"] else 0.0,
                                         peak_vram_gb=round(peak, 2))))
        return out, ref, pose, canny


def _font(size, font_path=None):
    for f in (font_path, "DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if f:
            try:
                return ImageFont.truetype(f, size)
            except OSError:
                continue
    return ImageFont.load_default()


def wrap_px(draw, text, font, max_w):
    lines, cur = [], ""
    for word in text.split():
        t = f"{cur} {word}".strip()
        if draw.textlength(t, font=font) <= max_w or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def draw_balloon(page, rect, text, font_path=None):
    if not text:
        return
    l, t, r, b = rect
    pw = r - l
    d = ImageDraw.Draw(page)
    fs = max(12, pw // 22)
    font = _font(fs, font_path)
    lines = wrap_px(d, text, font, int(pw * 0.42))
    lh = int(fs * 1.25)
    tw = max(d.textlength(x, font=font) for x in lines)
    th = lh * len(lines)
    padx, pady = int(fs * 1.1), int(fs * 0.8)
    x0, y0 = l + int(pw * 0.05), t + int((b - t) * 0.04)
    box = [x0, y0, x0 + tw + 2 * padx, y0 + th + 2 * pady]
    tail = [(box[0] + (box[2] - box[0]) * 0.35, box[3] - 4), (box[0] + (box[2] - box[0]) * 0.5, box[3] - 4),
            (box[0] + (box[2] - box[0]) * 0.3, box[3] + fs * 1.5)]
    d.polygon(tail, fill="white", outline="black")
    d.ellipse(box, fill="white", outline="black", width=3)
    for i, x in enumerate(lines):
        lw = d.textlength(x, font=font)
        d.text((box[0] + (box[2] - box[0] - lw) / 2, box[1] + pady + i * lh), x, fill="black", font=font)


def compose_page(panels, cfg, gutter=12, border=4, font_path=None):
    pw, ph = page_size(cfg)
    page = Image.new("RGB", (pw, ph), "white")
    d = ImageDraw.Draw(page)
    for item in panels:
        img, box = item[0], item[1]
        text = item[2] if len(item) > 2 else ""
        x, y, w, h = box
        l, t = int(x * pw) + gutter // 2, int(y * ph) + gutter // 2
        r, b = int((x + w) * pw) - gutter // 2, int((y + h) * ph) - gutter // 2
        page.paste(cover_resize(img, (r - l, b - t)), (l, t))
        draw_balloon(page, (l, t, r, b), text, font_path)
        d.rectangle([l, t, r, b], outline="black", width=border)
    return page


def run_cases(cases_json, out_dir, cfg: GenConfig, variants, monochrome=False, pose_detector=None, device=None):
    cases = json.load(open(cases_json))
    base = os.path.dirname(os.path.abspath(cases_json))
    os.makedirs(out_dir, exist_ok=True)
    cdir = os.path.join(out_dir, "_controls")
    os.makedirs(cdir, exist_ok=True)
    save_config(cfg, os.path.join(out_dir, "gen_config.json"))
    gm = GenMangaPipeline(cfg, device=device, pose_detector=pose_detector)
    rows = []
    for case in cases:
        layout = LAYOUTS[len(case["panels"])]
        for variant in variants:
            vdir = os.path.join(out_dir, variant)
            os.makedirs(vdir, exist_ok=True)
            pages = {s: [] for s in cfg.seeds}
            for k, (pnl, box) in enumerate(zip(case["panels"], layout)):
                ref_path = pnl["reference"] if os.path.isabs(pnl["reference"]) else os.path.join(base, pnl["reference"])
                results, ref, pose, canny = gm.panels(pnl["description"], ref_path, box, list(cfg.seeds), variant, monochrome)
                stem_c = f"{case['id']}_p{k}"
                ref.save(os.path.join(cdir, f"{stem_c}_ref.png"))
                pose.save(os.path.join(cdir, f"{stem_c}_pose.png"))
                canny.save(os.path.join(cdir, f"{stem_c}_canny.png"))
                gm.extractor.masks[gm.extractor.last_key].save(os.path.join(cdir, f"{stem_c}_mask.png"))
                for seed, img, meta in results:
                    path = os.path.join(vdir, f"{stem_c}_s{seed}.png")
                    img.save(path)
                    pages[seed].append((img, box, pnl.get("dialogue", "")))
                    rows.append(dict(case=case["id"], panel=k, seed=seed, variant=variant, image=path,
                                     reference=os.path.join(cdir, f"{stem_c}_ref.png"),
                                     canny=os.path.join(cdir, f"{stem_c}_canny.png"),
                                     prompt=meta["prompt"], description=pnl["description"], meta=json.dumps(meta)))
            for seed, items in pages.items():
                compose_page(items, cfg).save(os.path.join(vdir, f"{case['id']}_page_s{seed}.png"))
    with open(os.path.join(out_dir, "generations.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--style_lora", default="")
    ap.add_argument("--char_lora", default="")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--monochrome", action="store_true")
    a = ap.parse_args()
    cfg = GenConfig(style_lora_dir=a.style_lora, char_lora_dir=a.char_lora)
    run_cases(a.cases, a.out, cfg, a.variants.split(","), a.monochrome)


if __name__ == "__main__":
    main()

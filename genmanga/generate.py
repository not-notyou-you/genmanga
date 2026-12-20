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

from .config import GenConfig, save_config, save_environment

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
    "single_lora":     dict(pose=True,  canny=True,  style=False, char=False, detail=True, combined=True),
}


def page_size(cfg, ratio=1.4142):
    w = int(cfg.page_long_side / ratio) // 8 * 8
    return w, cfg.page_long_side


def gen_size(aspect, area=1024 * 1024, mult=64):
    h = (area / aspect) ** 0.5
    w = h * aspect
    return int(round(w / mult) * mult), int(round(h / mult) * mult)


def panel_size(cfg, box):
    pw, ph = page_size(cfg)
    size = gen_size((box[2] * pw) / (box[3] * ph), area=cfg.gen_area)
    if min(size) < cfg.min_gen_side:
        raise ValueError(f"ukuran generasi {size} di bawah min_gen_side={cfg.min_gen_side} "
                         f"(gen_area={cfg.gen_area}); periksa GenConfig")
    return tuple(size)


def size_matches(meta, size):
    s = meta.get("size") if isinstance(meta, dict) else None
    return s is not None and tuple(int(v) for v in s) == tuple(size)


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
    if v["char"] or v.get("combined"):
        parts.append(cfg.char_token)
    if v["style"] or v.get("combined"):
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


OPENPOSE_FROM_MEDIAPIPE = [0, None, 12, 14, 16, 11, 13, 15, 24, 26, 28, 23, 25, 27, 5, 2, 8, 7]
OPENPOSE_LIMBS = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
                  (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]
OPENPOSE_COLORS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0),
                   (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255),
                   (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85)]


def draw_openpose(points, size):
    import cv2
    w, h = size
    canvas = np.zeros((h, w, 3), np.uint8)
    stick = max(4, round(4 * max(size) / 512))
    for k, (i, j) in enumerate(OPENPOSE_LIMBS):
        if points[i] is None or points[j] is None:
            continue
        (x1, y1), (x2, y2) = points[i], points[j]
        length = float(np.hypot(x2 - x1, y2 - y1))
        angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        poly = cv2.ellipse2Poly((int((x1 + x2) / 2), int((y1 + y2) / 2)), (int(length / 2), stick), int(angle), 0, 360, 1)
        layer = canvas.copy()
        cv2.fillConvexPoly(layer, poly, OPENPOSE_COLORS[k])
        canvas = cv2.addWeighted(canvas, 0.4, layer, 0.6, 0)
    for k, p in enumerate(points):
        if p is not None:
            cv2.circle(canvas, (int(p[0]), int(p[1])), stick, OPENPOSE_COLORS[k], -1)
    return Image.fromarray(canvas)


def mediapipe_landmarks(img):
    try:
        import mediapipe as mp
        with mp.solutions.pose.Pose(static_image_mode=True, model_complexity=2, enable_segmentation=True,
                                    min_detection_confidence=0.3) as det:
            return det.process(np.asarray(img))
    except Exception:
        return None


def openpose_from_mediapipe(result, size, vis_thr=0.5):
    if result is None or result.pose_landmarks is None:
        return None
    w, h = size
    lm = result.pose_landmarks.landmark
    pts = []
    for m in OPENPOSE_FROM_MEDIAPIPE:
        if m is None:
            a, b = lm[11], lm[12]
            ok = a.visibility > vis_thr and b.visibility > vis_thr
            pts.append(((a.x + b.x) / 2 * w, (a.y + b.y) / 2 * h) if ok else None)
        else:
            pts.append((lm[m].x * w, lm[m].y * h) if lm[m].visibility > vis_thr else None)
    if sum(p is not None for p in pts) < 6:
        return None
    return draw_openpose(pts, size)


def is_blank(img, thr=10):
    return int(np.asarray(img).max()) < thr


class ControlExtractor:
    def __init__(self, cfg: GenConfig, pose_detector=None):
        if pose_detector is None:
            from controlnet_aux import OpenposeDetector
            pose_detector = OpenposeDetector.from_pretrained("lllyasviel/Annotators")
        self.openpose = pose_detector
        self.cfg = cfg
        self.cache = {}
        self.masks = {}
        self.pose_source = {}

    def person_mask(self, ref, r=None):
        import cv2
        import mediapipe as mp
        a = np.asarray(ref)
        h, w = a.shape[:2]
        r = r if r is not None else mediapipe_landmarks(ref)
        if r is None or r.pose_landmarks is None or r.segmentation_mask is None:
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
        mp_result = mediapipe_landmarks(ref)
        source = "openpose"
        if is_blank(pose) and self.cfg.pose_fallback == "mediapipe":
            fb = openpose_from_mediapipe(mp_result, size)
            if fb is not None:
                pose, source = fb, "mediapipe"
            else:
                source = "none"
        elif is_blank(pose):
            source = "none"
        self.pose_source[key] = source
        g = cv2.cvtColor(np.asarray(ref), cv2.COLOR_RGB2GRAY)
        if self.cfg.canny_blur > 1:
            k = self.cfg.canny_blur | 1
            g = cv2.bilateralFilter(g, k, 75, 75)
            g = cv2.GaussianBlur(g, (k, k), 0)
        edges = cv2.Canny(g, self.cfg.canny_low, self.cfg.canny_high)
        mask = self.person_mask(ref, mp_result) if self.cfg.canny_person_only else None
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
                              ("combined", cfg.combined_lora_dir, cfg.w_combined),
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
        import time
        t_start = time.time()
        c = self.cfg
        v = VARIANTS[variant]
        size = panel_size(c, box)
        prompt = build_prompt(desc, box, c, v, monochrome)
        ref, pose, canny = self.extractor(ref_path, size)
        joint_detail = v["detail"] and c.detail_mode == "joint"
        second_pass = v["detail"] and c.detail_mode == "second_pass" and "detail" in self.adapters
        base_names = [n for n in ("style", "char") if v[n]] + (["combined"] if v.get("combined") else []) \
            + (["detail"] if joint_detail else [])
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
                                         pose_source=self.extractor.pose_source.get(self.extractor.last_key, ""),
                                         peak_vram_gb=round(peak, 2))))
        per_image = (time.time() - t_start) / max(len(out), 1)
        for _, _, meta in out:
            meta["gen_seconds"] = round(per_image, 2)
        return out, ref, pose, canny


FONT_CANDIDATES = {
    "latin": ["DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf",
              "C:/Windows/Fonts/segoeui.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"],
    "ja": ["C:/Windows/Fonts/YuGothM.ttc", "C:/Windows/Fonts/msgothic.ttc", "C:/Windows/Fonts/meiryo.ttc",
           "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
           "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"],
    "zh": ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simsun.ttc",
           "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/System/Library/Fonts/PingFang.ttc"],
    "ko": ["C:/Windows/Fonts/malgun.ttf", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
           "/System/Library/Fonts/AppleSDGothicNeo.ttc"],
}


def text_script(text):
    for ch in text:
        o = ord(ch)
        if 0x3040 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF:
            return "ja"
        if 0xAC00 <= o <= 0xD7AF or 0x1100 <= o <= 0x11FF:
            return "ko"
    if any(0x4E00 <= ord(ch) <= 0x9FFF for ch in text):
        return "zh"
    return "latin"


def _font(size, font_path=None, text=""):
    script = text_script(text)
    order = [font_path] + FONT_CANDIDATES.get(script, []) + FONT_CANDIDATES["latin"]
    for f in order:
        if f:
            try:
                return ImageFont.truetype(f, size)
            except OSError:
                continue
    return ImageFont.load_default()


def wrap_px(draw, text, font, max_w):
    cjk = text_script(text) != "latin"
    tokens = list(text) if cjk else text.split()
    joiner = "" if cjk else " "
    lines, cur = [], ""
    for tok in tokens:
        t = (cur + joiner + tok) if cur else tok
        if draw.textlength(t, font=font) <= max_w or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = tok
    if cur:
        lines.append(cur)
    return lines


def _balloon_layout(d, text, font, fs, rect):
    l, t, r, b = rect
    lines = wrap_px(d, text, font, int((r - l) * 0.42))
    lh = int(fs * 1.3)
    tw = max(d.textlength(x, font=font) for x in lines)
    padx, pady = int(fs * 1.1), int(fs * 0.8)
    return lines, lh, int(tw + 2 * padx), int(lh * len(lines) + 2 * pady), pady


def place_balloon(rect, bw, bh, mask=None):
    l, t, r, b = rect
    mx, my = int((r - l) * 0.04), int((b - t) * 0.04)
    cands = [(l + mx, t + my), (r - mx - bw, t + my), ((l + r - bw) // 2, t + my),
             (l + mx, b - my - bh), (r - mx - bw, b - my - bh)]
    cands = [(max(l, x), max(t, y)) for x, y in cands]
    if mask is None:
        return cands[0], None
    m = np.asarray(mask.convert("L").resize((r - l, b - t))) > 127
    best, best_cost = cands[0], None
    for i, (x, y) in enumerate(cands):
        sub = m[y - t:y - t + bh, x - l:x - l + bw]
        cost = float(sub.mean()) if sub.size else 1.0
        cost += 0.02 * i
        if best_cost is None or cost < best_cost:
            best, best_cost = (x, y), cost
    ys, xs = np.nonzero(m)
    head = None
    if len(ys):
        top = ys.min()
        band = xs[ys <= top + max(3, int(0.08 * (b - t)))]
        head = (l + int(band.mean()), t + int(top + 0.06 * (b - t)))
    return best, head


def draw_balloon(page, rect, text, font_path=None, mask=None):
    if not text:
        return
    l, t, r, b = rect
    d = ImageDraw.Draw(page)
    fs = max(12, (r - l) // 22)
    font = _font(fs, font_path, text)
    lines, lh, bw, bh, pady = _balloon_layout(d, text, font, fs, rect)
    (x0, y0), head = place_balloon(rect, bw, bh, mask)
    box = [x0, y0, x0 + bw, y0 + bh]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    if head is None:
        tip = (box[0] + bw * 0.3, box[3] + fs * 1.5)
    else:
        dx, dy = head[0] - cx, head[1] - cy
        n = max(1e-6, (dx * dx + dy * dy) ** 0.5)
        reach = min(n, max(bw, bh) * 0.5 + fs * 2.0)
        tip = (cx + dx / n * reach, cy + dy / n * reach)
    ang = np.arctan2(tip[1] - cy, tip[0] - cx)
    base_w = fs * 0.7
    b1 = (cx + np.cos(ang + 1.57) * base_w, cy + np.sin(ang + 1.57) * base_w)
    b2 = (cx + np.cos(ang - 1.57) * base_w, cy + np.sin(ang - 1.57) * base_w)
    d.polygon([b1, b2, tip], fill="white", outline="black")
    d.ellipse(box, fill="white", outline="black", width=3)
    d.polygon([((b1[0] + cx) / 2, (b1[1] + cy) / 2), ((b2[0] + cx) / 2, (b2[1] + cy) / 2),
               ((tip[0] + cx * 3) / 4, (tip[1] + cy * 3) / 4)], fill="white")
    for i, x in enumerate(lines):
        lw = d.textlength(x, font=font)
        d.text((box[0] + (bw - lw) / 2, box[1] + pady + i * lh), x, fill="black", font=font)


def compose_page(panels, cfg, gutter=12, border=4, font_path=None):
    pw, ph = page_size(cfg)
    page = Image.new("RGB", (pw, ph), "white")
    d = ImageDraw.Draw(page)
    for item in panels:
        img, box = item[0], item[1]
        text = item[2] if len(item) > 2 else ""
        mask = item[3] if len(item) > 3 else None
        x, y, w, h = box
        l, t = int(x * pw) + gutter // 2, int(y * ph) + gutter // 2
        r, b = int((x + w) * pw) - gutter // 2, int((y + h) * ph) - gutter // 2
        page.paste(cover_resize(img, (r - l, b - t)), (l, t))
        m = cover_resize(mask.convert("RGB"), (r - l, b - t)) if mask is not None else None
        draw_balloon(page, (l, t, r, b), text, font_path, m)
        d.rectangle([l, t, r, b], outline="black", width=border)
    return page


def config_fingerprint(cfg):
    import hashlib
    from dataclasses import asdict
    d = {k: v for k, v in asdict(cfg).items() if k not in ("seeds", "gen_batch", "text_encoders_on_cpu", "controlnet_offload")}
    return hashlib.md5(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:12]


def run_cases(cases_json, out_dir, cfg: GenConfig, variants, monochrome=False, pose_detector=None, device=None,
              resume=True, verbose=True):
    import time
    cases = json.load(open(cases_json, encoding="utf-8"))
    base = os.path.dirname(os.path.abspath(cases_json))
    os.makedirs(out_dir, exist_ok=True)
    cdir = os.path.join(out_dir, "_controls")
    os.makedirs(cdir, exist_ok=True)
    save_config(cfg, os.path.join(out_dir, "gen_config.json"))
    save_environment(os.path.join(out_dir, "environment.json"), cfg)
    fp = config_fingerprint(cfg)
    gm = None
    rows = []
    total = sum(len(c["panels"]) for c in cases) * len(variants) * len(cfg.seeds)
    done, made, t0 = 0, 0, time.time()
    for case in cases:
        layout = LAYOUTS[len(case["panels"])]
        for variant in variants:
            vdir = os.path.join(out_dir, variant)
            os.makedirs(vdir, exist_ok=True)
            pages = {s: [] for s in cfg.seeds}
            for k, (pnl, box) in enumerate(zip(case["panels"], layout)):
                ref_path = pnl["reference"] if os.path.isabs(pnl["reference"]) else os.path.join(base, pnl["reference"])
                stem_c = f"{case['id']}_p{k}"
                expected = panel_size(cfg, box)
                cached, missing = {}, []
                for seed in cfg.seeds:
                    png = os.path.join(vdir, f"{stem_c}_s{seed}.png")
                    side = png[:-4] + ".json"
                    row = None
                    if resume and os.path.exists(png) and os.path.exists(side):
                        try:
                            row = json.load(open(side, encoding="utf-8"))
                        except (OSError, ValueError):
                            row = None
                    if row is not None and row.get("fingerprint") == fp and row.get("prompt_desc") == pnl["description"] \
                            and row.get("variant_spec") == VARIANTS[variant] \
                            and os.path.abspath(row.get("ref_source", "")) == os.path.abspath(ref_path) \
                            and size_matches(json.loads(row.get("meta") or "{}"), expected):
                        cached[seed] = row
                    else:
                        missing.append(seed)
                if missing:
                    if gm is None:
                        gm = GenMangaPipeline(cfg, device=device, pose_detector=pose_detector)
                    results, ref, pose, canny = gm.panels(pnl["description"], ref_path, box, missing, variant, monochrome)
                    ref.save(os.path.join(cdir, f"{stem_c}_ref.png"))
                    pose.save(os.path.join(cdir, f"{stem_c}_pose.png"))
                    canny.save(os.path.join(cdir, f"{stem_c}_canny.png"))
                    gm.extractor.masks[gm.extractor.last_key].save(os.path.join(cdir, f"{stem_c}_mask.png"))
                    for seed, img, meta in results:
                        path = os.path.join(vdir, f"{stem_c}_s{seed}.png")
                        img.save(path)
                        row = dict(case=case["id"], panel=k, seed=seed, variant=variant, image=path,
                                   reference=os.path.join(cdir, f"{stem_c}_ref.png"),
                                   canny=os.path.join(cdir, f"{stem_c}_canny.png"),
                                   prompt=meta["prompt"], description=pnl["description"], meta=json.dumps(meta))
                        with open(path[:-4] + ".json", "w", encoding="utf-8") as f:
                            json.dump(dict(row, fingerprint=fp, prompt_desc=pnl["description"], ref_source=ref_path,
                                           variant_spec=VARIANTS[variant]), f)
                        cached[seed] = dict(row, fingerprint=fp)
                    made += len(results)
                for seed in cfg.seeds:
                    row = {key: cached[seed][key] for key in ("case", "panel", "seed", "variant", "image", "reference",
                                                              "canny", "prompt", "description", "meta")}
                    rows.append(row)
                    mpath = os.path.join(cdir, f"{stem_c}_mask.png")
                    mimg = Image.open(mpath) if os.path.exists(mpath) else None
                    pages[seed].append((Image.open(row["image"]).convert("RGB"), box, pnl.get("dialogue", ""), mimg))
                done += len(cfg.seeds)
                if verbose:
                    el = time.time() - t0
                    eta = el / made * (total - done) if made else 0
                    print(f"[{done}/{total}] {case['id']} panel {k} {variant}: {len(missing)} baru, "
                          f"{len(cfg.seeds) - len(missing)} dari cache | {el / 60:.1f} mnt berjalan, sisa ~{eta / 60:.0f} mnt",
                          flush=True)
            for seed, items in pages.items():
                compose_page(items, cfg).save(os.path.join(vdir, f"{case['id']}_page_s{seed}.png"))
    gen_csv = os.path.join(out_dir, "generations.csv")
    keep = []
    if os.path.exists(gen_csv):
        with open(gen_csv, newline="", encoding="utf-8") as f:
            keep = [r for r in csv.DictReader(f) if r.get("variant") not in set(variants)]
    with open(gen_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        w.writeheader()
        w.writerows(keep + rows)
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

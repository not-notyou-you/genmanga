# genmanga/evaluate.py
import argparse
import itertools
import json
import os

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from skimage.metrics import structural_similarity

COCO17_FROM_MEDIAPIPE = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
LEGACY_WEIGHTS = (0.5, 0.3, 0.2)


def load_rgb(path, size=None):
    img = Image.open(path).convert("RGB")
    if size is not None and img.size != size:
        img = img.resize(size, Image.LANCZOS)
    return img


class PoseScorer:
    def __init__(self, vis_thr=0.5, model_complexity=2):
        import mediapipe as mp
        self.mp = mp.solutions.pose
        self.det = self.mp.Pose(static_image_mode=True, model_complexity=model_complexity, min_detection_confidence=0.3)
        self.vis_thr = vis_thr

    def keypoints(self, img):
        a = np.asarray(img)
        r = self.det.process(a)
        if not r.pose_landmarks:
            return None
        h, w = a.shape[:2]
        lm = r.pose_landmarks.landmark
        xy = np.array([[lm[i].x * w, lm[i].y * h] for i in COCO17_FROM_MEDIAPIPE])
        vis = np.array([lm[i].visibility for i in COCO17_FROM_MEDIAPIPE])
        return xy, vis

    def score(self, gen, ref, pck_alpha=0.1):
        ref = ref.resize(gen.size, Image.LANCZOS)
        kr = self.keypoints(ref)
        if kr is None:
            return dict(pose_ref_detected=0)
        kg = self.keypoints(gen)
        if kg is None:
            return dict(pose_ref_detected=1, pose_gen_detected=0, pose_acc_bbox=np.nan, pose_acc_bbox_fail0=0.0,
                        pose_acc_imgdiag=np.nan, pck=np.nan, pck_fail0=0.0, pose_joints=0)
        (pr, vr), (pg, vg) = kr, kg
        m = (vr > self.vis_thr) & (vg > self.vis_thr)
        if m.sum() < 4:
            m = vr > self.vis_thr
        d = np.linalg.norm(pg[m] - pr[m], axis=1)
        vis_ref = pr[vr > self.vis_thr]
        bbox_diag = float(np.linalg.norm(vis_ref.max(0) - vis_ref.min(0))) if len(vis_ref) > 1 else 1.0
        img_diag = float(np.hypot(*gen.size))
        acc = float(100 * max(0.0, 1 - d.mean() / bbox_diag))
        pck = float((d <= pck_alpha * bbox_diag).mean())
        return dict(pose_ref_detected=1, pose_gen_detected=1, pose_acc_bbox=acc, pose_acc_bbox_fail0=acc, pck_fail0=pck,
                    pose_acc_imgdiag=float(100 * max(0.0, 1 - d.mean() / img_diag)),
                    pck=pck, pose_joints=int(m.sum()))


def canny(img, lo=80, hi=160):
    g = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY)
    return cv2.Canny(g, lo, hi)


def edge_scores(gen, control_canny, tol=3):
    ref = np.asarray(control_canny.convert("L").resize(gen.size, Image.NEAREST)) > 127
    ge = canny(gen) > 0
    ssim_v = structural_similarity(ge.astype(np.uint8) * 255, ref.astype(np.uint8) * 255, data_range=255)
    dt_ref = cv2.distanceTransform((~ref).astype(np.uint8), cv2.DIST_L2, 3)
    dt_gen = cv2.distanceTransform((~ge).astype(np.uint8), cv2.DIST_L2, 3)
    prec = float((dt_ref[ge] <= tol).mean()) if ge.any() else 0.0
    rec = float((dt_gen[ref] <= tol).mean()) if ref.any() else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    chamfer = float((dt_ref[ge].mean() if ge.any() else np.nan) + (dt_gen[ref].mean() if ref.any() else np.nan)) / 2
    return dict(edge_ssim=float(ssim_v), edge_precision=prec, edge_recall=rec, edge_f1=f1, edge_chamfer=chamfer)


def aesthetic_components(img):
    g = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY)
    e = cv2.Canny(g, 50, 150)
    density = float((e > 0).mean())
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = bw == 0
    black_ratio = float(ink.mean())
    contrast = black_ratio * (1 - float(g.std()) / 255)
    bimodality = float(((g < 64) | (g > 192)).mean())
    smooth = 1 - float(np.abs(g.astype(np.float32) - cv2.medianBlur(g, 5).astype(np.float32)).mean()) / 255
    dt = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 3)
    skel = (cv2.ximgproc.thinning(ink.astype(np.uint8) * 255) > 0) if hasattr(cv2, "ximgproc") else (dt > 0) & (dt >= cv2.dilate(dt, np.ones((3, 3))))
    widths = 2 * dt[skel]
    stroke_cv = float(widths.std() / widths.mean()) if widths.size > 10 else 0.0
    legacy_edge_var = float(np.var(e) / 255)
    legacy = LEGACY_WEIGHTS[0] * density * legacy_edge_var + LEGACY_WEIGHTS[1] * contrast + LEGACY_WEIGHTS[2] * smooth
    return dict(aes_edge_density=density, aes_stroke_cv=stroke_cv, aes_contrast=contrast, aes_bimodality=bimodality,
                aes_smoothness=smooth, aes_legacy_score=float(legacy))


def image_quality(img):
    a = np.asarray(img.convert("RGB"))
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    s = 1024 / max(g.shape)
    g1 = cv2.resize(g, (round(g.shape[1] * s), round(g.shape[0] * s)), interpolation=cv2.INTER_AREA)
    lap = float(np.log1p(cv2.Laplacian(g1, cv2.CV_64F).var()))
    f = a.astype(np.float32)
    rg = f[..., 0] - f[..., 1]
    yb = 0.5 * (f[..., 0] + f[..., 1]) - f[..., 2]
    colorful = float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))
    return dict(detail_sharpness=lap, colorfulness=colorful, rms_contrast=float(g.astype(np.float32).std() / 255))


class Embedder:
    def __init__(self, device=None):
        import torch
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor
        self.torch = torch
        self.device = device
        self.clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
        self.clip_p = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
        self.dino = AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()
        self.dino_p = AutoImageProcessor.from_pretrained("facebook/dinov2-base")

    def clip_image(self, imgs):
        with self.torch.no_grad():
            x = self.clip_p(images=imgs, return_tensors="pt").to(self.device)
            f = self.clip.get_image_features(**x)
        return (f / f.norm(dim=-1, keepdim=True)).cpu().numpy()

    def clip_text(self, texts):
        with self.torch.no_grad():
            x = self.clip_p(text=texts, return_tensors="pt", padding=True, truncation=True, max_length=77).to(self.device)
            f = self.clip.get_text_features(**x)
        return (f / f.norm(dim=-1, keepdim=True)).cpu().numpy()

    def dino_image(self, imgs):
        with self.torch.no_grad():
            x = self.dino_p(images=imgs, return_tensors="pt").to(self.device)
            f = self.dino(**x).last_hidden_state[:, 0]
        return (f / f.norm(dim=-1, keepdim=True)).cpu().numpy()


class AnimeAestheticScorer:
    def __init__(self, model="cafeai/cafe_aesthetic", device=None):
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = AutoImageProcessor.from_pretrained(model)
        self.model = AutoModelForImageClassification.from_pretrained(model).to(self.device).eval()
        labels = {i: l.lower() for i, l in self.model.config.id2label.items()}
        self.bad = next((i for i, l in labels.items() if "not" in l), None)

    def __call__(self, imgs):
        out = []
        for i in range(0, len(imgs), 16):
            with self.torch.no_grad():
                x = self.proc(images=imgs[i:i + 16], return_tensors="pt").to(self.device)
                p = self.torch.softmax(self.model(**x).logits, -1).cpu().numpy()
            out.append(1 - p[:, self.bad] if self.bad is not None else p.max(1))
        return np.concatenate(out)


def batched(fn, imgs, bs=16):
    return np.concatenate([fn(imgs[i:i + bs]) for i in range(0, len(imgs), bs)])


def distribution_metrics(gen_paths, ref_paths, device=None, size=299):
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.kid import KernelInceptionDistance

    def load(paths):
        arr = [np.asarray(load_rgb(p).resize((size, size), Image.BICUBIC)) for p in paths]
        return torch.from_numpy(np.stack(arr)).permute(0, 3, 1, 2)

    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    kid = KernelInceptionDistance(subset_size=min(50, len(gen_paths), len(ref_paths)), normalize=False).to(device)
    for chunk in range(0, len(ref_paths), 32):
        x = load(ref_paths[chunk:chunk + 32]).to(device)
        fid.update(x, real=True)
        kid.update(x, real=True)
    for chunk in range(0, len(gen_paths), 32):
        x = load(gen_paths[chunk:chunk + 32]).to(device)
        fid.update(x, real=False)
        kid.update(x, real=False)
    km, ks = kid.compute()
    return dict(fid=float(fid.compute()), kid_mean=float(km), kid_std=float(ks), n_gen=len(gen_paths), n_ref=len(ref_paths))


class LPIPSScorer:
    def __init__(self, device=None):
        import lpips
        import torch
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.torch = torch
        self.m = lpips.LPIPS(net="alex").to(device).eval()
        self.device = device

    def _t(self, img, size=512):
        a = np.asarray(img.convert("RGB").resize((size, size), Image.BICUBIC)).astype(np.float32) / 127.5 - 1
        return self.torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).to(self.device)

    def __call__(self, a, b):
        with self.torch.no_grad():
            return float(self.m(self._t(a), self._t(b)).item())


def evaluate(generations_csv, char_ref_dir, style_ref_dir, out_dir, device=None, do_pose=True,
             pose_scorer=None, embedder=None, lpips_scorer=None, distribution_fn=None, aesthetic_scorer="auto"):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(generations_csv)
    pose = pose_scorer or (PoseScorer() if do_pose else None)
    emb = embedder or Embedder(device)
    lp = lpips_scorer or LPIPSScorer(device)
    distribution_fn = distribution_fn or distribution_metrics

    char_refs = sorted(os.path.join(char_ref_dir, f) for f in os.listdir(char_ref_dir) if f.endswith(".png"))
    style_refs = sorted(os.path.join(style_ref_dir, f) for f in os.listdir(style_ref_dir) if f.endswith(".png"))
    char_imgs = [load_rgb(p) for p in char_refs]
    char_dino = batched(emb.dino_image, char_imgs)
    char_clip = batched(emb.clip_image, char_imgs)
    char_dino_c = char_dino.mean(0) / np.linalg.norm(char_dino.mean(0))
    char_clip_c = char_clip.mean(0) / np.linalg.norm(char_clip.mean(0))

    rows = []
    gen_imgs = [load_rgb(p) for p in df["image"]]
    g_dino = batched(emb.dino_image, gen_imgs)
    g_clip = batched(emb.clip_image, gen_imgs)
    t_clip = batched(emb.clip_text, df["description"].tolist())
    anime_aes = None
    if aesthetic_scorer == "auto":
        try:
            aesthetic_scorer = AnimeAestheticScorer()
        except Exception as e:
            print("Anime aesthetic scorer tidak tersedia:", type(e).__name__, str(e)[:120])
            aesthetic_scorer = None
    if aesthetic_scorer is not None:
        anime_aes = aesthetic_scorer(gen_imgs)
        del aesthetic_scorer
    for i, r in df.iterrows():
        gen = gen_imgs[i]
        ref = load_rgb(r["reference"])
        rec = dict(case=r["case"], panel=r["panel"], seed=r["seed"], variant=r["variant"], image=r["image"])
        if pose:
            rec.update(pose.score(gen, ref))
        rec.update(edge_scores(gen, load_rgb(r["canny"])))
        rec.update(aesthetic_components(gen))
        rec.update(image_quality(gen))
        rec["clip_score"] = float(100 * max(0.0, g_clip[i] @ t_clip[i]))
        rec["char_dino_sim"] = float(g_dino[i] @ char_dino_c)
        rec["char_clip_sim"] = float(g_clip[i] @ char_clip_c)
        rec["lpips_to_ref"] = lp(gen, ref)
        if anime_aes is not None:
            rec["anime_aesthetic"] = float(anime_aes[i])
        rows.append(rec)
    res = pd.DataFrame(rows)

    cross, div = [], []
    for (v, c, s), g in res.groupby(["variant", "case", "seed"]):
        ks = g.index.tolist()
        for a, b in itertools.combinations(ks, 2):
            cross.append(dict(variant=v, case=c, seed=s, cross_panel_dino=float(g_dino[a] @ g_dino[b])))
    for (v, c, p), g in res.groupby(["variant", "case", "panel"]):
        ks = g.index.tolist()
        for a, b in itertools.combinations(ks, 2):
            div.append(dict(variant=v, case=c, panel=p, lpips_diversity=lp(gen_imgs[a], gen_imgs[b])))
    cross_df, div_df = pd.DataFrame(cross), pd.DataFrame(div)

    dist = []
    ref_pool = char_refs + style_refs
    for v, g in res.groupby("variant"):
        d = distribution_fn(g["image"].tolist(), ref_pool)
        d["variant"] = v
        dist.append(d)
    dist_df = pd.DataFrame(dist)

    res.to_csv(os.path.join(out_dir, "per_image.csv"), index=False)
    if len(cross_df):
        cross_df.to_csv(os.path.join(out_dir, "cross_panel.csv"), index=False)
    if len(div_df):
        div_df.to_csv(os.path.join(out_dir, "diversity.csv"), index=False)
    dist_df.to_csv(os.path.join(out_dir, "distribution.csv"), index=False)
    return res, cross_df, div_df, dist_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", required=True)
    ap.add_argument("--char_ref", required=True)
    ap.add_argument("--style_ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no_pose", action="store_true")
    a = ap.parse_args()
    evaluate(a.generations, a.char_ref, a.style_ref, a.out, do_pose=not a.no_pose)


if __name__ == "__main__":
    main()

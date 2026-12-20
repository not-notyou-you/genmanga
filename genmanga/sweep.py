# genmanga/sweep.py
import gc
import itertools
import json
import os
from dataclasses import replace

import numpy as np
import pandas as pd
from PIL import Image

from .config import GenConfig
from .generate import GenMangaPipeline, LAYOUTS


def colorfulness(img):
    from .evaluate import image_quality
    return image_quality(img)["colorfulness"]


def rms_contrast(img):
    from .evaluate import image_quality
    return image_quality(img)["rms_contrast"]


def run(out_dir, cfg: GenConfig, refs, description=None, canny_scales=(0.0, 0.15, 0.30), char_weights=(1.0, 1.3),
        seeds=(0, 1, 2), device=None, pose_detector=None):
    if isinstance(refs, str):
        refs = [dict(reference=refs, description=description)]
    os.makedirs(out_dir, exist_ok=True)
    gm = GenMangaPipeline(cfg, device=device, pose_detector=pose_detector)
    rows = []
    try:
        for ri, r in enumerate(refs):
            box = tuple(r.get("box", LAYOUTS[1][0]))
            for cs, cw in itertools.product(canny_scales, char_weights):
                gm.cfg = replace(cfg, cn_scale_canny=cs if cs > 0 else cfg.cn_scale_canny)
                if "char" in gm.adapters:
                    gm.adapters["char"] = cw
                variant = "full" if cs > 0 else "full_no_canny"
                results, ref, pose, canny = gm.panels(r["description"], r["reference"], box, list(seeds), variant)
                ref.save(os.path.join(out_dir, f"ref{ri}.png"))
                canny.save(os.path.join(out_dir, f"ref{ri}_canny.png"))
                for seed, img, meta in results:
                    path = os.path.join(out_dir, f"ref{ri}_canny{cs:.2f}_char{cw:.2f}_s{seed}.png")
                    img.save(path)
                    rows.append(dict(ref_id=ri, canny_scale=cs, char_weight=cw, seed=seed, image=path,
                                     description=r["description"], reference=os.path.join(out_dir, f"ref{ri}.png"),
                                     canny=os.path.join(out_dir, f"ref{ri}_canny.png"), meta=json.dumps(meta)))
    finally:
        gm.cfg = cfg
        del gm
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "sweep_generations.csv"), index=False)
    return df


def score(df, char_ref_dir, out_dir, embedder=None, pose_scorer=None):
    from .evaluate import Embedder, PoseScorer, edge_scores, load_rgb
    emb = embedder or Embedder()
    ps = pose_scorer or PoseScorer()
    refs = [Image.open(os.path.join(char_ref_dir, f)).convert("RGB")
            for f in sorted(os.listdir(char_ref_dir)) if f.endswith(".png")]
    c = emb.dino_image(refs).mean(0)
    c = c / np.linalg.norm(c)
    imgs = [load_rgb(p) for p in df.image]
    d = emb.dino_image(imgs)
    ci = emb.clip_image(imgs)
    ct = emb.clip_text(df.description.tolist())
    out = []
    for i, r in df.iterrows():
        img = imgs[i]
        rec = dict(r)
        rec.update(ps.score(img, load_rgb(r.reference)))
        rec.update(edge_scores(img, load_rgb(r.canny)))
        rec["char_dino_sim"] = float(d[i] @ c)
        rec["clip_score"] = float(100 * max(0.0, ci[i] @ ct[i]))
        rec["colorfulness"] = colorfulness(img)
        rec["rms_contrast"] = rms_contrast(img)
        out.append(rec)
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(out_dir, "sweep_scores.csv"), index=False)
    return res


def summarize(res, min_pose=95.0, pose_margin=2.0):
    cols = ["pose_acc_bbox", "pose_gen_detected", "char_dino_sim", "clip_score", "colorfulness", "rms_contrast", "edge_f1"]
    cols = [c for c in cols if c in res]
    g = res.groupby(["canny_scale", "char_weight"])[cols].mean().reset_index()
    if "pose_acc_bbox" in g:
        g["pose_effective"] = g.pose_acc_bbox.fillna(0) * g.get("pose_gen_detected", 1.0)
        ok = g[(g.pose_acc_bbox.fillna(0) >= min_pose) & (g.pose_gen_detected >= 0.9)]
        pool = ok if len(ok) else g[g.pose_effective >= g.pose_effective.max() - pose_margin]
    else:
        ok = pool = g
    def z(x):
        s = x.std(ddof=0)
        return (x - x.mean()) / s if s and s == s else x * 0.0
    score = (z(pool.char_dino_sim) + z(pool.colorfulness) + 0.5 * z(pool.clip_score)).fillna(0.0)
    pool = pool.assign(score=score)
    best = pool.loc[pool.score.idxmax()]
    g["memenuhi_pose"] = g.index.isin(ok.index)
    return g, dict(canny_scale=float(best.canny_scale), char_weight=float(best.char_weight))

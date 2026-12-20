# genmanga/data_prep.py
import argparse
import csv
import hashlib
import json
import os
from dataclasses import asdict

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter, ImageOps
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .config import PrepConfig, seed_everything

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def list_images(folder):
    out = []
    for root, _, files in os.walk(folder):
        for f in sorted(files):
            if f.lower().endswith(IMG_EXT):
                out.append(os.path.join(root, f))
    return out


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def dhash(img, size):
    g = img.convert("L").resize((size + 1, size), Image.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def laplacian_var(img, short_side=512):
    g = np.asarray(img.convert("L"))
    h, w = g.shape
    s = short_side / min(h, w)
    g = cv2.resize(g, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def color_hist(img, bins):
    a = np.asarray(img.convert("RGB").resize((256, 256), Image.BILINEAR))
    feats = []
    for c in range(3):
        h, _ = np.histogram(a[..., c], bins=bins, range=(0, 256))
        feats.append(h / h.sum())
    return np.concatenate(feats)


def iqr_bounds(x, k):
    q1, q3 = np.percentile(x, [25, 75])
    return q1 - k * (q3 - q1), q3 + k * (q3 - q1)


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def thumb(img, size=64):
    a = np.asarray(img.convert("L").resize((size, size), Image.BILINEAR), dtype=np.float32).flatten()
    a = a - a.mean()
    return a / (np.linalg.norm(a) + 1e-6)


def group_by_hash(hashes, thr, thumbs=None, min_corr=None):
    n = len(hashes)
    uf = UnionFind(n)
    H = np.stack(hashes).astype(np.uint8)
    pairs = []
    for i in range(n):
        d = (H[i + 1:] != H[i]).sum(1)
        for j in np.where(d <= thr)[0]:
            if thumbs is not None and float(thumbs[i] @ thumbs[i + 1 + j]) < min_corr:
                continue
            uf.union(i, i + 1 + j)
            pairs.append((i, i + 1 + int(j), int(d[j])))
    return [uf.find(i) for i in range(n)], pairs


def resize_short(img, short, resample=Image.LANCZOS):
    w, h = img.size
    s = short / min(w, h)
    return img.resize((round(w * s), round(h * s)), resample)


def preprocess_image(img, cfg):
    img = img.convert("RGB")
    img = ImageOps.autocontrast(img, cutoff=cfg.autocontrast_cutoff)
    downscale = min(img.size) > cfg.target_short_side
    if downscale and cfg.pre_blur_sigma > 0:
        img = img.filter(ImageFilter.GaussianBlur(cfg.pre_blur_sigma))
    img = resize_short(img, cfg.target_short_side)
    img = img.filter(ImageFilter.UnsharpMask(cfg.unsharp_radius, cfg.unsharp_percent, cfg.unsharp_threshold))
    return img, downscale


def quality_vs_plain(original, processed, cfg):
    plain = resize_short(original.convert("RGB"), cfg.target_short_side)
    a = np.asarray(plain.convert("L"))
    b = np.asarray(processed.convert("L"))
    return (
        float(structural_similarity(a, b, data_range=255)),
        float(peak_signal_noise_ratio(a, b, data_range=255)),
    )


def run(src, dst, token, base_caption, cfg: PrepConfig):
    seed_everything(cfg.seed)
    os.makedirs(os.path.join(dst, "train"), exist_ok=True)
    os.makedirs(os.path.join(dst, "val"), exist_ok=True)
    if not os.path.isdir(src):
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {src}")
    paths = list_images(src)
    if len(paths) < 10:
        raise FileNotFoundError(f"Hanya {len(paths)} gambar di {src}. Salin dataset ke folder ini terlebih dahulu.")
    recs = []
    for p in paths:
        im = Image.open(p)
        im.load()
        recs.append(dict(path=p, img=im.convert("RGB"), w=im.width, h=im.height, md5=md5(p)))

    report = dict(source=src, config=asdict(cfg), n_raw=len(recs), removed={})

    seen, exact = {}, []
    for i, r in enumerate(recs):
        if r["md5"] in seen:
            exact.append(i)
        else:
            seen[r["md5"]] = i
    keep = [i for i in range(len(recs)) if i not in set(exact)]
    report["removed"]["exact_duplicate"] = [os.path.basename(recs[i]["path"]) for i in exact]

    hashes = [dhash(recs[i]["img"], cfg.dhash_size) for i in keep]
    thumbs = [thumb(recs[i]["img"]) for i in keep]
    roots, pairs = group_by_hash(hashes, cfg.dup_hamming_threshold, thumbs, cfg.dup_min_corr)
    best = {}
    for k, i in enumerate(keep):
        area = recs[i]["w"] * recs[i]["h"]
        if roots[k] not in best or area > best[roots[k]][1]:
            best[roots[k]] = (i, area)
    near = [i for k, i in enumerate(keep) if best[roots[k]][0] != i]
    report["near_duplicate_pairs"] = [
        dict(a=os.path.basename(recs[keep[a]]["path"]), b=os.path.basename(recs[keep[b]]["path"]), hamming=d)
        for a, b, d in pairs
    ]
    report["removed"]["near_duplicate"] = [os.path.basename(recs[i]["path"]) for i in near]
    keep = [i for i in keep if i not in set(near)]

    low = [i for i in keep if min(recs[i]["w"], recs[i]["h"]) < cfg.min_short_side]
    report["removed"]["low_resolution"] = [os.path.basename(recs[i]["path"]) for i in low]
    keep = [i for i in keep if i not in set(low)]

    sharp = np.array([laplacian_var(recs[i]["img"]) for i in keep])
    lo, hi = iqr_bounds(np.log(sharp + 1e-6), cfg.iqr_k)
    sharp_out = [keep[k] for k, v in enumerate(np.log(sharp + 1e-6)) if v < lo or v > hi]
    report["sharpness"] = dict(metric="log Laplacian variance at 512px short side", lower=float(lo), upper=float(hi),
                               median_raw=float(np.median(sharp)))
    report["removed"]["sharpness_outlier"] = [os.path.basename(recs[i]["path"]) for i in sharp_out]
    keep = [i for i in keep if i not in set(sharp_out)]

    X = np.stack([color_hist(recs[i]["img"], cfg.hist_bins) for i in keep])
    Xs = StandardScaler().fit_transform(X)
    pca = PCA(n_components=cfg.pca_variance, svd_solver="full", random_state=cfg.seed).fit(Xs)
    Z = pca.transform(Xs) / np.sqrt(pca.explained_variance_)
    dist = np.linalg.norm(Z, axis=1)
    _, chi = iqr_bounds(dist, cfg.iqr_k)
    color_out = [keep[k] for k, d in enumerate(dist) if d > chi]
    report["pca"] = dict(features=f"RGB histogram {cfg.hist_bins} bins x 3 channels, standardized",
                         n_components=int(pca.n_components_),
                         explained_variance=float(pca.explained_variance_ratio_.sum()),
                         distance="Mahalanobis in PCA space", threshold=float(chi))
    report["removed"]["color_outlier"] = [os.path.basename(recs[i]["path"]) for i in color_out]
    keep = [i for i in keep if i not in set(color_out)]

    split_hashes = [dhash(recs[i]["img"], cfg.dhash_size) for i in keep]
    groups, _ = group_by_hash(split_hashes, cfg.dup_hamming_threshold * 2)
    uniq = sorted(set(groups))
    rng = np.random.default_rng(cfg.seed)
    rng.shuffle(uniq)
    n_val_groups = max(1, round(len(uniq) * cfg.val_ratio))
    val_groups = set(uniq[:n_val_groups])

    rows, ssims, psnrs, sharp_before, sharp_after = [], [], [], [], []
    for k, i in enumerate(keep):
        r = recs[i]
        out, down = preprocess_image(r["img"], cfg)
        s, p = quality_vs_plain(r["img"], out, cfg)
        split = "val" if groups[k] in val_groups else "train"
        stem = os.path.splitext(os.path.basename(r["path"]))[0].replace(" ", "_")
        op = os.path.join(dst, split, f"{stem}.png")
        out.save(op)
        with open(os.path.join(dst, split, f"{stem}.txt"), "w", encoding="utf-8") as f:
            f.write(f"{token}, {base_caption}")
        sb, sa = laplacian_var(r["img"]), laplacian_var(out)
        ssims.append(s)
        psnrs.append(p)
        sharp_before.append(sb)
        sharp_after.append(sa)
        rows.append(dict(file=os.path.basename(r["path"]), out=op, split=split, w=r["w"], h=r["h"],
                         out_w=out.width, out_h=out.height, upscaled=not down and min(r["w"], r["h"]) < cfg.target_short_side,
                         ssim_vs_plain=round(s, 4), psnr_vs_plain=round(p, 2),
                         sharp_before=round(sb, 1), sharp_after=round(sa, 1)))

    def stat(v):
        v = np.asarray(v)
        return dict(mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                    min=float(v.min()), max=float(v.max()))

    report["n_final"] = len(rows)
    report["n_train"] = sum(r["split"] == "train" for r in rows)
    report["n_val"] = sum(r["split"] == "val" for r in rows)
    report["n_upscaled"] = sum(r["upscaled"] for r in rows)
    report["quality_vs_plain_resize"] = dict(ssim=stat(ssims), psnr_db=stat(psnrs))
    report["sharpness_before_after"] = dict(before=stat(sharp_before), after=stat(sharp_after))
    reasons = {}
    for reason, files in report["removed"].items():
        for fn in files:
            reasons.setdefault(fn, reason)
    kept = {os.path.basename(r["file"]): r["split"] for r in rows}
    prov = []
    for r in recs:
        fn = os.path.basename(r["path"])
        prov.append(dict(file=fn, md5=r["md5"], width=r["w"], height=r["h"],
                         status=f"dipakai ({kept[fn]})" if fn in kept else f"dibuang: {reasons.get(fn, 'lainnya')}",
                         source_url="", creator="", license="", notes=""))
    with open(os.path.join(dst, "provenance.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(prov[0].keys()))
        w.writeheader()
        w.writerows(prov)
    with open(os.path.join(dst, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(dst, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def write_provenance(raw_dir, data_dir):
    rep = json.load(open(os.path.join(data_dir, "report.json"), encoding="utf-8"))
    man = pd.read_csv(os.path.join(data_dir, "manifest.csv"))
    kept = dict(zip(man.file, man.split))
    reasons = {}
    for reason, files in rep["removed"].items():
        for fn in files:
            reasons.setdefault(fn, reason)
    rows = []
    for p in list_images(raw_dir):
        fn = os.path.basename(p)
        im = Image.open(p)
        rows.append(dict(file=fn, md5=md5(p), width=im.width, height=im.height,
                         status=f"dipakai ({kept[fn]})" if fn in kept else f"dibuang: {reasons.get(fn, 'lainnya')}",
                         source_url="", creator="", license="", notes=""))
    out = pd.DataFrame(rows)
    path = os.path.join(data_dir, "provenance.csv")
    if os.path.exists(path):
        old = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8", encoding_errors="replace")
        manual = ["source_url", "creator", "license", "notes"]
        if "md5" in old and all(c in old for c in manual):
            prev = old.drop_duplicates("md5").set_index("md5")[manual]
            for c in manual:
                out[c] = [prev.at[m, c] if m in prev.index and prev.at[m, c] else v for m, v in zip(out.md5, out[c])]
    out.to_csv(path, index=False, encoding="utf-8")
    return out


def merge_datasets(sources, dst):
    import shutil
    for split in ("train", "val"):
        os.makedirs(os.path.join(dst, split), exist_ok=True)
    n = 0
    for tag, src in sources.items():
        for split in ("train", "val"):
            d = os.path.join(src, split)
            if not os.path.isdir(d):
                continue
            for f in sorted(os.listdir(d)):
                if f.endswith((".png", ".txt")):
                    shutil.copy(os.path.join(d, f), os.path.join(dst, split, f"{tag}_{f}"))
                    n += f.endswith(".png")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--token", required=True)
    ap.add_argument("--caption", required=True)
    ap.add_argument("--short_side", type=int, default=768)
    a = ap.parse_args()
    cfg = PrepConfig(target_short_side=a.short_side)
    rep = run(a.src, a.dst, a.token, a.caption, cfg)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("config", "near_duplicate_pairs")}, indent=2))


if __name__ == "__main__":
    main()

# genmanga/report.py
import glob
import json
import os

import numpy as np
import pandas as pd
from PIL import Image

VARIANT_ORDER = ["base", "base_cn", "full", "full_no_cn", "full_no_pose", "full_no_canny",
                 "full_no_style", "full_no_char", "full_no_detail"]

VARIANT_LABEL = {
    "base": "Base (tanpa apa pun)",
    "base_cn": "Base + ControlNet",
    "full": "FULL (semua komponen)",
    "full_no_cn": "Full tanpa ControlNet",
    "full_no_pose": "Full tanpa Pose",
    "full_no_canny": "Full tanpa Canny",
    "full_no_style": "Full tanpa LoRA style",
    "full_no_char": "Full tanpa LoRA karakter",
    "full_no_detail": "Full tanpa Detailer",
}

KEY_METRICS = [
    ("pose_gen_detected", "Pose terdeteksi", "higher", 1.0),
    ("pose_acc_bbox", "Akurasi pose (%)", "higher", 1.0),
    ("pck", "PCK@0.1", "higher", 1.0),
    ("edge_f1", "Edge F1", "higher", 1.0),
    ("clip_score", "CLIP score", "higher", 1.0),
    ("char_dino_sim", "Kemiripan karakter (DINOv2)", "higher", 1.0),
    ("char_clip_sim", "Kemiripan karakter (CLIP)", "higher", 1.0),
    ("aes_legacy_score", "Aesthetic score (lama)", "higher", 1.0),
    ("aes_contrast", "Kontras", "higher", 1.0),
    ("lpips_to_ref", "LPIPS ke referensi", "lower", 1.0),
]


def _display(obj):
    try:
        from IPython.display import display
        display(obj)
    except ImportError:
        print(obj)


def _title(text):
    try:
        from IPython.display import Markdown, display
        display(Markdown(f"### {text}"))
    except ImportError:
        print(f"\n=== {text} ===")


def _imgs(paths_titles, ncols, cell=3.2, suptitle=None):
    import matplotlib.pyplot as plt
    n = len(paths_titles)
    if n == 0:
        print("(tidak ada gambar)")
        return
    nrows = int(np.ceil(n / ncols))
    first = Image.open(paths_titles[0][0])
    ratio = first.height / first.width
    fig, axes = plt.subplots(nrows, ncols, figsize=(cell * ncols, cell * ratio * nrows + 0.6), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (p, t) in zip(axes.flat, paths_titles):
        if p and os.path.exists(p):
            ax.imshow(Image.open(p).convert("RGB"))
        ax.set_title(t, fontsize=9)
    if suptitle:
        fig.suptitle(suptitle, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.show()


def _order(variants):
    known = [v for v in VARIANT_ORDER if v in variants]
    return known + sorted(v for v in variants if v not in known)


def prep_summary(rep_style, rep_char):
    rows = []
    for name, r in (("Style", rep_style), ("Karakter", rep_char)):
        rm = {k: len(v) for k, v in r["removed"].items()}
        q = r["quality_vs_plain_resize"]
        rows.append({
            "Dataset": name, "Awal": r["n_raw"], "Duplikat persis": rm.get("exact_duplicate", 0),
            "Mirip (near-dup)": rm.get("near_duplicate", 0), "Resolusi rendah": rm.get("low_resolution", 0),
            "Outlier ketajaman": rm.get("sharpness_outlier", 0), "Outlier warna (PCA)": rm.get("color_outlier", 0),
            "Akhir": r["n_final"], "Train": r["n_train"], "Val": r["n_val"],
            "Komponen PCA": r["pca"]["n_components"], "Varians PCA": f"{r['pca']['explained_variance']:.1%}",
            "SSIM": f"{q['ssim']['mean']:.3f} ± {q['ssim']['std']:.3f}",
            "PSNR (dB)": f"{q['psnr_db']['mean']:.2f} ± {q['psnr_db']['std']:.2f}",
        })
    df = pd.DataFrame(rows).set_index("Dataset").T
    _title("Audit & preprocessing dataset")
    _display(df)
    return df


def show_samples(data_dir, n=8, title=None):
    files = sorted(glob.glob(os.path.join(data_dir, "train", "*.png")))
    rng = np.random.default_rng(0)
    pick = sorted(rng.choice(len(files), size=min(n, len(files)), replace=False)) if files else []
    items = []
    for i in pick:
        cap_path = os.path.splitext(files[i])[0] + ".txt"
        cap = open(cap_path).read().strip() if os.path.exists(cap_path) else ""
        items.append((files[i], (cap[:60] + "…") if len(cap) > 60 else cap))
    _title(title or f"Contoh data: {os.path.basename(data_dir)}")
    _imgs(items, ncols=4)


def show_captions(cap_style, cap_char):
    _title("Caption otomatis")
    rows = []
    for name, c in (("Style", cap_style), ("Karakter", cap_char)):
        rows.append({"Dataset": name, "Token": c["token"], "Jumlah gambar": c["n_images"],
                     "Tag diserap token": ", ".join(c["absorbed_by_token"]),
                     "Tag variabel teratas": ", ".join(c["top_variable_tags"][:12])})
    df = pd.DataFrame(rows).set_index("Dataset")
    _display(df)
    return df


def show_training(root):
    import matplotlib.pyplot as plt
    _title("Training LoRA")
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, name, label in zip(axes, ["lora_style", "lora_char"], ["LoRA style", "LoRA karakter"]):
        log_path = os.path.join(root, name, "log.csv")
        if not os.path.exists(log_path):
            ax.set_title(f"{label}: log tidak ada")
            continue
        log = pd.read_csv(log_path)
        ax.plot(log.step, log.train_loss, alpha=0.25, color="tab:blue", lw=0.8)
        ax.plot(log.step, log.train_loss.ewm(span=50).mean(), color="tab:blue", label="train (EMA 50)")
        v = log.dropna(subset=["val_loss"])
        ax.plot(v.step, v.val_loss, "o-", color="tab:orange", label="validasi")
        sel_path = os.path.join(root, name, "checkpoint_selection.csv")
        if os.path.exists(sel_path):
            sel = pd.read_csv(sel_path)
            best = int(sel.loc[sel.score.idxmax(), "step"])
            ax.axvline(best, color="tab:green", ls="--", label=f"terpilih (step {best})")
        ax.set_title(label)
        ax.set_xlabel("step")
        ax.set_ylabel("loss")
        ax.legend()
        summ_path = os.path.join(root, name, "summary.json")
        if os.path.exists(summ_path):
            s = json.load(open(summ_path))
            c = s.get("config", {})
            rows.append({"LoRA": label, "Gambar train": s.get("n_train"), "Gambar val": s.get("n_val"),
                         "Caption unik": s.get("unique_captions"), "Parameter dilatih": f"{s.get('trainable_params', 0):,}",
                         "Step": c.get("max_train_steps"), "Resolusi": c.get("resolution"), "Rank": c.get("rank"),
                         "LR": c.get("learning_rate"), "Val loss terbaik": round(s.get("best_val_loss", float("nan")), 5),
                         "Step val terbaik": s.get("best_val_step")})
    plt.tight_layout()
    plt.show()
    if rows:
        _display(pd.DataFrame(rows).set_index("LoRA").T)


def show_selection(root):
    import matplotlib.pyplot as plt
    _title("Seleksi checkpoint (identitas DINOv2 + CLIP score)")
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    tables = []
    for ax, name, label in zip(axes, ["lora_style", "lora_char"], ["LoRA style", "LoRA karakter"]):
        p = os.path.join(root, name, "checkpoint_selection.csv")
        if not os.path.exists(p):
            ax.set_title(f"{label}: belum ada")
            continue
        d = pd.read_csv(p).sort_values("step")
        best = d.loc[d.score.idxmax()]
        ax2 = ax.twinx()
        ax.plot(d.step, d.identity_dino, "o-", color="tab:purple", label="identitas DINOv2")
        ax2.plot(d.step, d.clip_score, "s--", color="tab:gray", label="CLIP score")
        ax.axvline(best.step, color="tab:green", ls="--")
        ax.set_title(f"{label} — terpilih step {int(best.step)}")
        ax.set_xlabel("step")
        ax.set_ylabel("identitas DINOv2")
        ax2.set_ylabel("CLIP score")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower right")
        t = d[["step", "identity_dino", "clip_score", "diversity", "score"]].round(4).copy()
        t.insert(0, "LoRA", label)
        t["terpilih"] = np.where(t.step == best.step, "✓", "")
        tables.append(t)
    plt.tight_layout()
    plt.show()
    if tables:
        _display(pd.concat(tables).set_index(["LoRA", "step"]))


def show_controls(gen_dir):
    cdir = os.path.join(gen_dir, "_controls")
    refs = sorted(glob.glob(os.path.join(cdir, "*_ref.png")))
    _title("Input kontrol per panel (referensi → mask orang → OpenPose → Canny)")
    items = []
    for r in refs:
        stem = r[:-len("_ref.png")]
        name = os.path.basename(stem)
        items += [(r, f"{name}: referensi"), (stem + "_mask.png", "mask orang"),
                  (stem + "_pose.png", "OpenPose"), (stem + "_canny.png", "Canny")]
    _imgs(items, ncols=4, cell=3.0)


def show_variant_grid(gen_dir, case=None, panel=0, seeds=None):
    gens = pd.read_csv(os.path.join(gen_dir, "generations.csv"))
    case = case or gens.case.iloc[0]
    g = gens[(gens.case == case) & (gens.panel == panel)]
    seeds = seeds or sorted(g.seed.unique())
    variants = _order(g.variant.unique())
    items = []
    for v in variants:
        for s in seeds:
            row = g[(g.variant == v) & (g.seed == s)]
            items.append((row.image.iloc[0] if len(row) else None, f"{VARIANT_LABEL.get(v, v)}\nseed {s}"))
    _title(f"Hasil per varian — kasus {case}, panel {panel} (baris = varian, kolom = seed)")
    _imgs(items, ncols=len(seeds), cell=2.6)


def show_pages(gen_dir, case=None, seed=0, variants=None):
    gens = pd.read_csv(os.path.join(gen_dir, "generations.csv"))
    case = case or gens.case.iloc[0]
    variants = variants or _order(gens.variant.unique())
    items = [(os.path.join(gen_dir, v, f"{case}_page_s{seed}.png"), VARIANT_LABEL.get(v, v)) for v in variants]
    _title(f"Halaman komik lengkap — kasus {case}, seed {seed}")
    _imgs(items, ncols=3, cell=4.0)


def key_metrics(res, highlight=True):
    rows = []
    for v in _order(res.variant.unique()):
        g = res[res.variant == v]
        rec = {"Varian": VARIANT_LABEL.get(v, v), "n": len(g)}
        for col, label, _, _ in KEY_METRICS:
            if col in g:
                x = g[col].astype(float).dropna()
                rec[label] = f"{x.mean():.3f} ± {x.std(ddof=1):.3f}" if len(x) > 1 else (f"{x.mean():.3f}" if len(x) else "–")
                rec[f"_{col}"] = x.mean() if len(x) else np.nan
        if "peak_vram_gb" in g:
            rec["VRAM puncak (GB)"] = f"{g.peak_vram_gb.max():.1f}"
        rows.append(rec)
    df = pd.DataFrame(rows).set_index("Varian")
    shown = df[[c for c in df.columns if not c.startswith("_")]]
    _title("Metrik utama per varian (mean ± SD)")
    print("Arah lebih baik: ↑ semua metrik kecuali LPIPS ke referensi (↓). Hijau = terbaik per kolom.")
    if highlight:
        def style(col):
            key = next((k for k, l, _, _ in KEY_METRICS if l == col.name), None)
            if key is None or f"_{key}" not in df:
                return [""] * len(col)
            vals = df[f"_{key}"]
            if vals.isna().all():
                return [""] * len(col)
            lower = next(d for k, _, d, _ in KEY_METRICS if k == key) == "lower"
            best = vals.idxmin() if lower else vals.idxmax()
            return ["background-color: #c8e6c9; font-weight: bold" if i == best else "" for i in col.index]
        try:
            _display(shown.style.apply(style, axis=0))
        except Exception:
            _display(shown)
    else:
        _display(shown)
    return shown


def add_peak_vram(res, generations_csv):
    g = pd.read_csv(generations_csv)
    g["peak_vram_gb"] = g.meta.apply(lambda m: json.loads(m).get("peak_vram_gb", np.nan))
    return res.merge(g[["image", "peak_vram_gb"]], on="image", how="left")


def show_metric_bars(res, metrics=("pose_acc_bbox", "edge_f1", "clip_score", "char_dino_sim")):
    import matplotlib.pyplot as plt
    labels = {k: l for k, l, _, _ in KEY_METRICS}
    variants = _order(res.variant.unique())
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 4.2))
    for ax, m in zip(np.atleast_1d(axes), metrics):
        if m not in res:
            continue
        g = res.groupby("variant")[m]
        mean = g.mean().reindex(variants)
        sd = g.std().reindex(variants)
        colors = ["tab:green" if v == "full" else ("tab:red" if v == "base" else "tab:gray") for v in variants]
        ax.barh(range(len(variants)), mean.values, xerr=sd.values, color=colors, alpha=0.8)
        ax.set_yticks(range(len(variants)))
        ax.set_yticklabels([VARIANT_LABEL.get(v, v) for v in variants], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(labels.get(m, m), fontsize=10)
    plt.tight_layout()
    plt.show()


def show_distribution(dist):
    _title("Kemiripan distribusi (FID/KID) — hanya bermakna bila n_gen besar")
    d = dist.copy()
    d["Varian"] = d.variant.map(lambda v: VARIANT_LABEL.get(v, v))
    d = d.set_index("Varian")[["n_gen", "n_ref", "fid", "kid_mean", "kid_std"]].round(4)
    _display(d)
    if d.n_gen.max() < 50:
        print(f"Peringatan: hanya {int(d.n_gen.max())} gambar per varian. FID butuh ratusan gambar; "
              "jangan laporkan FID ini sebagai temuan. KID sedikit lebih stabil tetapi tetap lemah.")
    return d


def show_tests(tests, alpha=0.05):
    _title("Uji signifikansi berpasangan: FULL vs tiap varian (Wilcoxon + koreksi Holm)")
    if tests is None or len(tests) == 0:
        print("Tidak ada uji yang bisa dihitung.")
        return
    labels = {k: l for k, l, _, _ in KEY_METRICS}
    t = tests[tests.metric.isin(labels)].copy()
    t["Varian"] = t.variant.map(lambda v: VARIANT_LABEL.get(v, v))
    t["Metrik"] = t.metric.map(lambda m: labels.get(m, m))
    t = t[["Varian", "Metrik", "n_pairs", "mean_ref", "mean_variant", "p", "p_holm", "rank_biserial", "significant_0.05"]]
    t.columns = ["Varian", "Metrik", "Pasangan", "Mean FULL", "Mean varian", "p", "p (Holm)", "Efek (r)", "Signifikan"]
    n_sig = int(t["Signifikan"].sum())
    min_p = 2 * 0.5 ** int(t["Pasangan"].max())
    print(f"{n_sig} dari {len(t)} perbandingan signifikan pada α = {alpha}.")
    if min_p >= alpha:
        print(f"Catatan: dengan {int(t['Pasangan'].max())} pasangan, p terkecil yang mungkin = {min_p:.4f} ≥ {alpha}, "
              "sehingga tidak ada hasil yang BISA signifikan. Tambah kasus/seed.")
    t["_o"] = t["Varian"].map({VARIANT_LABEL.get(v, v): i for i, v in enumerate(VARIANT_ORDER)})
    t = t.sort_values(["_o", "Metrik"]).drop(columns="_o").round(4).set_index(["Varian", "Metrik"])
    try:
        _display(t.style.format(precision=4).apply(
            lambda r: ["background-color: #c8e6c9" if r["Signifikan"] else ""] * len(r), axis=1))
    except Exception:
        _display(t)

# genmanga/report.py
import glob
import json
import os

import numpy as np
import pandas as pd
from PIL import Image

VARIANT_ORDER = ["base", "base_cn", "full", "full_no_cn", "full_no_pose", "full_no_canny",
                 "full_no_style", "full_no_char", "full_no_detail", "single_lora",
                 "sota_t2i_adapter", "sota_ip_adapter", "sota_animagine4", "diffsensei"]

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
    "single_lora": "1 LoRA gabungan (bukan 3 terpisah)",
    "sota_t2i_adapter": "SOTA: T2I-Adapter Pose",
    "sota_ip_adapter": "SOTA: ControlNet + IP-Adapter",
    "sota_animagine4": "SOTA: Animagine XL 4.0 + ControlNet",
    "diffsensei": "SOTA: DiffSensei",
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
    ("anime_aesthetic", "Estetika anime (model)", "higher", 1.0),
    ("detail_sharpness", "Ketajaman detail", "higher", 1.0),
    ("colorfulness", "Kecerahan warna", "higher", 1.0),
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
        cap = open(cap_path, encoding="utf-8", errors="replace").read().strip() if os.path.exists(cap_path) else ""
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
            s = json.load(open(summ_path, encoding="utf-8"))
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
        rec = {"Varian": VARIANT_LABEL.get(v, v), "Gambar": len(g),
               "Panel": g[["case", "panel"]].drop_duplicates().shape[0] if "case" in g else len(g)}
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
    g["gen_seconds"] = g.meta.apply(lambda m: json.loads(m).get("gen_seconds", np.nan))
    return res.drop(columns=[c for c in ("peak_vram_gb", "gen_seconds") if c in res]).merge(
        g[["image", "peak_vram_gb", "gen_seconds"]], on="image", how="left")


def show_efficiency(res):
    _title("Efisiensi produksi per varian (detik per panel, VRAM puncak)")
    if "gen_seconds" not in res:
        print("Data waktu belum ada (generasi dibuat sebelum pencatatan waktu ditambahkan).")
        return
    rows = []
    for v in _order(res.variant.unique()):
        g = res[res.variant == v]
        t = g.gen_seconds.dropna()
        rows.append({"Varian": VARIANT_LABEL.get(v, v), "Detik/panel (median)": round(t.median(), 1) if len(t) else np.nan,
                     "Detik/panel (mean ± SD)": f"{t.mean():.1f} ± {t.std():.1f}" if len(t) > 1 else "–",
                     "Halaman 3 panel (menit)": round(3 * t.median() / 60, 2) if len(t) else np.nan,
                     "VRAM puncak (GB)": round(g.peak_vram_gb.max(), 1) if "peak_vram_gb" in g and g.peak_vram_gb.notna().any() else np.nan})
    _display(pd.DataFrame(rows).set_index("Varian"))
    print("Catatan: waktu diukur pada GPU ini; varian SOTA memakai CPU offload sehingga lebih lambat dan tidak sebanding langsung.")


def show_cross_panel(cross_csv):
    _title("Konsistensi karakter lintas panel (DINOv2, antar-panel dalam satu halaman)")
    if not os.path.exists(cross_csv):
        print("Belum ada data lintas panel (butuh kasus dengan ≥ 2 panel).")
        return None
    c = pd.read_csv(cross_csv)
    per_case = c.groupby(["variant", "case"]).cross_panel_dino.mean().reset_index()
    t = per_case.groupby("variant").cross_panel_dino.agg(["mean", "std", "count"]).reindex(_order(per_case.variant.unique()))
    t.index = [VARIANT_LABEL.get(v, v) for v in t.index]
    t.columns = ["Rata-rata", "SD (antar kasus)", "Jumlah kasus"]
    _display(t.round(4))
    return per_case


def show_diversity(div_csv):
    _title("Keragaman antar-seed (LPIPS; lebih tinggi = lebih beragam, terlalu rendah = mode collapse)")
    if not os.path.exists(div_csv):
        print("Belum ada data keragaman.")
        return
    d = pd.read_csv(div_csv)
    t = d.groupby("variant").lpips_diversity.agg(["mean", "std", "count"]).reindex(_order(d.variant.unique()))
    t.index = [VARIANT_LABEL.get(v, v) for v in t.index]
    t.columns = ["Rata-rata", "SD", "Pasangan"]
    _display(t.round(4))


def show_tradeoff(res, structure="pose_acc_bbox", aesthetics=("anime_aesthetic", "aes_legacy_score")):
    import matplotlib.pyplot as plt
    from .stats import aggregate_units
    _title("Trade-off kontrol struktur vs estetika (titik = rata-rata per varian)")
    aes = [a for a in aesthetics if a in res]
    if structure not in res or not aes:
        print("Kolom metrik belum lengkap.")
        return
    u = aggregate_units(res)
    fig, axes = plt.subplots(1, len(aes), figsize=(6.5 * len(aes), 5), squeeze=False)
    for ax, a in zip(axes[0], aes):
        m = u.groupby("variant")[[structure, a]].mean()
        for v, r in m.iterrows():
            ax.scatter(r[structure], r[a], s=60, color="tab:green" if v == "full" else
                       ("tab:purple" if str(v).startswith("sota") else "tab:gray"))
            ax.annotate(VARIANT_LABEL.get(v, v), (r[structure], r[a]), fontsize=7, xytext=(4, 3), textcoords="offset points")
        ax.set_xlabel("Akurasi pose (%)" if structure == "pose_acc_bbox" else structure)
        ax.set_ylabel({k: l for k, l, _, _ in KEY_METRICS}.get(a, a))
    plt.tight_layout()
    plt.show()


def show_aesthetic_validity(res):
    from scipy import stats as st
    _title("Validasi Manga Aesthetic Score terhadap model estetika anime (proksi, bukan pengganti penilaian manusia)")
    if "anime_aesthetic" not in res:
        print("Kolom anime_aesthetic tidak ada (model estetika gagal dimuat).")
        return
    rows = []
    for col, label in [("aes_legacy_score", "Manga Aesthetic Score (bobot lama)"), ("aes_edge_density", "Edge density"),
                       ("aes_contrast", "Kontras H/P"), ("aes_smoothness", "Smoothness"), ("aes_stroke_cv", "Variasi tebal garis")]:
        if col in res:
            x = res[[col, "anime_aesthetic"]].dropna()
            r = st.spearmanr(x[col], x["anime_aesthetic"])
            rows.append({"Komponen": label, "Spearman ρ": round(float(r.statistic), 3), "p": float(r.pvalue), "n": len(x)})
    _display(pd.DataFrame(rows).set_index("Komponen"))
    print("ρ mendekati 0 atau negatif berarti komponen tersebut tidak sejalan dengan penilai estetika independen; "
          "bobot dapat dikalibrasi ulang dengan rating manusia (tahap 9).")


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
        print(f"Peringatan: hanya {int(d.n_gen.max())} gambar per varian. FID tidak stabil di bawah ratusan gambar; "
              "KID lebih stabil untuk sampel kecil tetapi variansnya tetap besar.")
    return d


def show_tests(tests, alpha=0.05):
    _title("Uji signifikansi berpasangan: FULL vs tiap varian (Wilcoxon + koreksi Holm; unit = panel, rata-rata seed)")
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


def show_sweep(res, table, best, seeds=None, ref_id=None):
    _title("Uji bobot Canny × LoRA karakter")
    seeds = seeds or sorted(res.seed.unique())
    ref_ids = [ref_id] if ref_id is not None else sorted(res.ref_id.unique()) if "ref_id" in res else [None]
    for rid in ref_ids:
        sub = res if rid is None else res[res.ref_id == rid]
        items = []
        for _, r in table.iterrows():
            for sd in seeds:
                row = sub[(sub.canny_scale == r.canny_scale) & (sub.char_weight == r.char_weight) & (sub.seed == sd)]
                items.append((row.image.iloc[0] if len(row) else None,
                              f"Canny {r.canny_scale:.2f} | char {r.char_weight:.1f}\nseed {sd}"))
        _imgs(items, ncols=len(seeds), cell=2.6, suptitle=None if rid is None else f"Referensi {rid}")
    t = table.rename(columns={"canny_scale": "Bobot Canny", "char_weight": "Bobot LoRA karakter",
                              "pose_acc_bbox": "Akurasi pose (%)", "pose_gen_detected": "Pose terdeteksi",
                              "char_dino_sim": "Kemiripan karakter", "clip_score": "CLIP score",
                              "colorfulness": "Kecerahan warna", "rms_contrast": "Kontras", "edge_f1": "Edge F1",
                              "memenuhi_pose": "Pose ≥ 95%", "pose_effective": "Pose efektif"}).round(3)
    print("Rata-rata atas semua referensi dan seed. Kecerahan warna & kontras lebih tinggi = tidak pudar. "
          "Setelan dipilih di antara yang pose-nya ≥ 95%; bila tidak ada, di antara yang pose efektifnya "
          "(akurasi × deteksi) paling tinggi (selisih ≤ 2 poin): kemiripan karakter + kecerahan warna + 0.5 × CLIP score (z-score).")
    try:
        mask = (table.canny_scale == best["canny_scale"]) & (table.char_weight == best["char_weight"])
        _display(t.style.apply(lambda r: ["background-color: #c8e6c9; font-weight: bold" if mask.iloc[r.name] else ""] * len(r), axis=1))
    except Exception:
        _display(t)
    print(f"Setelan terpilih: bobot Canny = {best['canny_scale']}, bobot LoRA karakter = {best['char_weight']}")


def show_strength_curve(per_image, metrics=(("pose_acc_bbox", "Akurasi pose (%)"), ("edge_f1", "Edge F1"),
                                             ("clip_score", "CLIP score"), ("char_dino_sim", "Kemiripan karakter"),
                                             ("anime_aesthetic", "Estetika anime (model)"),
                                             ("aes_legacy_score", "Manga Aesthetic Score"),
                                             ("colorfulness", "Kecerahan warna"))):
    import matplotlib.pyplot as plt
    from scipy import stats as st
    d = per_image[per_image.variant.str.startswith("strength_")].copy()
    if not len(d):
        print("Belum ada data kurva kekuatan.")
        return
    d["m"] = d.variant.str.replace("strength_", "").astype(float)
    metrics = [(c, l) for c, l in metrics if c in d and d[c].notna().any()]
    _title("Kurva kekuatan ControlNet: kontrol struktur vs estetika")
    units = d.groupby(["m", "case", "panel"], as_index=False)[[c for c, _ in metrics]].mean()
    ncol = 4
    nrow = int(np.ceil(len(metrics) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.3 * nrow), squeeze=False)
    rows = []
    for ax, (c, l) in zip(axes.flat, metrics):
        g = units.groupby("m")[c]
        mean, sem = g.mean(), g.sem()
        ax.errorbar(mean.index, mean.values, yerr=1.96 * sem.values, marker="o", capsize=3)
        ax.set_title(l, fontsize=10)
        ax.set_xlabel("pengali kekuatan ControlNet")
        x = units[["m", c]].dropna()
        r = st.spearmanr(x.m, x[c]) if x[c].nunique() > 1 else None
        rows.append({"Metrik": l, "Spearman ρ (kekuatan vs metrik)": round(float(r.statistic), 3) if r else np.nan,
                     "p": float(r.pvalue) if r else np.nan, "n unit": len(x),
                     "Nilai pada 0×": round(float(mean.iloc[0]), 3), "Nilai pada 1×": round(float(mean.get(1.0, np.nan)), 3)})
    for ax in list(axes.flat)[len(metrics):]:
        ax.axis("off")
    plt.tight_layout()
    plt.show()
    _display(pd.DataFrame(rows).set_index("Metrik"))
    print("Error bar = 95% CI antar unit (kasus × panel, rata-rata seed).")


def show_story(result, seed=0):
    _title(f"Naskah → halaman komik{': ' + result['title'] if result.get('title') else ''}")
    _display(pd.DataFrame(result["plan"]).set_index(["page", "panel"]))
    t = result["timing"]
    print(f"{t['pages']} halaman, {t['panels']} panel, {t['images']} gambar | total {t['total_seconds'] / 60:.1f} menit "
          f"(perencanaan {t['planning_seconds']:.0f} dtk) | ±{t['seconds_per_page']:.0f} dtk per halaman")
    pages = [p for p in result["pages"] if p.endswith(f"_s{seed}.png") and os.path.exists(p)]
    _imgs([(p, os.path.basename(p)) for p in pages], ncols=min(3, max(1, len(pages))), cell=4.5)

# genmanga/rating.py
import os
import shutil

import numpy as np
import pandas as pd


def make_kit(generations_csv, out_dir, n_per_variant=10, variants=None, seed=0):
    g = pd.read_csv(generations_csv)
    if variants:
        g = g[g.variant.isin(variants)]
    rng = np.random.default_rng(seed)
    pick = []
    for v, grp in g.groupby("variant"):
        idx = rng.choice(len(grp), size=min(n_per_variant, len(grp)), replace=False)
        pick.append(grp.iloc[sorted(idx)])
    sel = pd.concat(pick).sample(frac=1, random_state=seed).reset_index(drop=True)
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    sel["item_id"] = [f"item_{i:03d}" for i in range(len(sel))]
    for _, r in sel.iterrows():
        shutil.copy(r.image, os.path.join(img_dir, f"{r.item_id}.png"))
    sel[["item_id", "image", "variant", "case", "panel", "seed"]].to_csv(os.path.join(out_dir, "_kunci_jangan_dibagikan.csv"), index=False)
    sheet = pd.DataFrame({"item_id": sel.item_id, "rater": "", "rating_estetika_1_5": "", "rating_kesesuaian_teks_1_5": "",
                          "rating_kemiripan_karakter_1_5": "", "catatan": ""})
    sheet.to_csv(os.path.join(out_dir, "lembar_rating.csv"), index=False)
    with open(os.path.join(out_dir, "PETUNJUK.txt"), "w", encoding="utf-8") as f:
        f.write("Beri nilai 1 (sangat buruk) sampai 5 (sangat baik) untuk setiap gambar di folder images.\n"
                "Isi lembar_rating.csv: satu baris per gambar per penilai (salin baris bila penilai lebih dari satu).\n"
                "Estetika = kualitas visual gaya manga. Kesesuaian teks = cocok dengan deskripsi panel.\n"
                "Kemiripan karakter = mirip karakter target. Jangan buka file _kunci_jangan_dibagikan.csv.\n")
    return sel


def load_ratings(kit_dir, column="rating_estetika_1_5"):
    key = pd.read_csv(os.path.join(kit_dir, "_kunci_jangan_dibagikan.csv"))
    sheet = pd.read_csv(os.path.join(kit_dir, "lembar_rating.csv"))
    sheet = sheet.dropna(subset=[column])
    agg = sheet.groupby("item_id")[column].mean().rename("rating").reset_index()
    out = key.merge(agg, on="item_id")
    n_raters = sheet.groupby("item_id").size().mean() if len(sheet) else 0
    return out[["image", "variant", "rating"]], float(n_raters)


def inter_rater(kit_dir, column="rating_estetika_1_5"):
    from scipy import stats
    sheet = pd.read_csv(os.path.join(kit_dir, "lembar_rating.csv")).dropna(subset=[column])
    wide = sheet.pivot_table(index="item_id", columns="rater", values=column)
    if wide.shape[1] < 2:
        return None
    rhos = [stats.spearmanr(wide[a], wide[b], nan_policy="omit").statistic
            for i, a in enumerate(wide.columns) for b in wide.columns[i + 1:]]
    return float(np.nanmean(rhos))

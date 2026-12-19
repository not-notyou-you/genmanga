# genmanga/stats.py
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

METRICS = ["pose_gen_detected", "pose_acc_bbox", "pose_acc_bbox_fail0", "pck", "pck_fail0", "edge_f1", "edge_ssim", "edge_chamfer", "aes_legacy_score", "aes_contrast",
           "aes_stroke_cv", "aes_smoothness", "anime_aesthetic", "detail_sharpness", "colorfulness", "rms_contrast", "clip_score", "char_dino_sim", "char_clip_sim", "lpips_to_ref"]
UNIT = ("case", "panel")
LOWER_IS_BETTER = {"edge_chamfer", "lpips_to_ref"}


def bootstrap_ci(x, n=5000, alpha=0.05, seed=0):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def aggregate_units(df, unit=UNIT, metrics=METRICS):
    cols = [m for m in metrics if m in df]
    return df.groupby(["variant"] + list(unit), as_index=False)[cols].mean()


def summarize(df, metrics=METRICS, unit=UNIT):
    n_img = df.groupby("variant").size()
    df = aggregate_units(df, unit, metrics) if unit else df
    out = []
    for v, g in df.groupby("variant"):
        rec = dict(variant=v, n_units=len(g), n_images=int(n_img.get(v, len(g))))
        for m in metrics:
            if m not in g:
                continue
            x = g[m].astype(float)
            lo, hi = bootstrap_ci(x)
            rec[f"{m}_mean"] = x.mean()
            rec[f"{m}_std"] = x.std(ddof=1)
            rec[f"{m}_ci95"] = f"[{lo:.4f}, {hi:.4f}]"
        out.append(rec)
    return pd.DataFrame(out)


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_tests(df, reference="full", metrics=METRICS, unit=UNIT):
    keys = list(unit)
    df = aggregate_units(df, unit, metrics)
    ref = df[df.variant == reference].set_index(keys)
    rows = []
    for v in sorted(set(df.variant) - {reference}):
        oth = df[df.variant == v].set_index(keys)
        common = ref.index.intersection(oth.index)
        for m in metrics:
            if m not in df:
                continue
            a = ref.loc[common, m].astype(float)
            b = oth.loc[common, m].astype(float)
            ok = ~(a.isna() | b.isna())
            a, b = a[ok].values, b[ok].values
            if len(a) < 5 or np.allclose(a, b):
                continue
            w = stats.wilcoxon(a, b, zero_method="wilcox")
            min_p = 2 * 0.5 ** len(a)
            diff = a - b
            pos, neg = (diff > 0).sum(), (diff < 0).sum()
            rbc = (pos - neg) / max(pos + neg, 1)
            rows.append(dict(reference=reference, variant=v, metric=m, n_pairs=len(a),
                             mean_ref=a.mean(), mean_variant=b.mean(), mean_diff=diff.mean(),
                             wilcoxon_W=float(w.statistic), p=float(w.pvalue), min_attainable_p=min_p, rank_biserial=float(rbc),
                             better="lower" if m in LOWER_IS_BETTER else "higher"))
    cols = ["reference", "variant", "metric", "n_pairs", "mean_ref", "mean_variant", "mean_diff", "wilcoxon_W", "p",
            "min_attainable_p", "rank_biserial", "better"]
    res = pd.DataFrame(rows, columns=cols)
    res["p_holm"] = np.nan
    res["significant_0.05"] = False
    if len(res):
        for m, g in res.groupby("metric"):
            res.loc[g.index, "p_holm"] = holm(g["p"].values)
        res["significant_0.05"] = res["p_holm"] < 0.05
    return res


def cross_panel_tests(cross, reference="full"):
    cols = ["reference", "variant", "metric", "n_pairs", "mean_ref", "mean_variant", "mean_diff", "p", "rank_biserial",
            "p_holm", "significant_0.05"]
    if cross is None or len(cross) == 0:
        return pd.DataFrame(columns=cols)
    per_case = cross.groupby(["variant", "case"], as_index=False).cross_panel_dino.mean()
    ref = per_case[per_case.variant == reference].set_index("case").cross_panel_dino
    rows = []
    for v in sorted(set(per_case.variant) - {reference}):
        b = per_case[per_case.variant == v].set_index("case").cross_panel_dino
        common = ref.index.intersection(b.index)
        if len(common) < 5:
            continue
        x, y = ref.loc[common].values, b.loc[common].values
        if np.allclose(x, y):
            continue
        w = stats.wilcoxon(x, y)
        d = x - y
        rows.append(dict(reference=reference, variant=v, metric="cross_panel_dino", n_pairs=len(common),
                         mean_ref=x.mean(), mean_variant=y.mean(), mean_diff=d.mean(), p=float(w.pvalue),
                         rank_biserial=float(((d > 0).sum() - (d < 0).sum()) / max((d != 0).sum(), 1))))
    out = pd.DataFrame(rows, columns=cols[:-2])
    out["p_holm"] = holm(out.p.values) if len(out) else []
    out["significant_0.05"] = out.p_holm < 0.05
    return out


def required_pairs(n_comparisons, alpha=0.05):
    n = 1
    while 2 * 0.5 ** n * n_comparisons >= alpha:
        n += 1
    return n


def friedman(df, metrics=METRICS, unit=UNIT):
    keys = list(unit)
    df = aggregate_units(df, unit, metrics)
    rows = []
    for m in metrics:
        if m not in df:
            continue
        wide = df.pivot_table(index=keys, columns="variant", values=m).dropna()
        if wide.shape[0] < 5 or wide.shape[1] < 3 or np.allclose(wide.values, wide.values[:, :1]):
            continue
        s = stats.friedmanchisquare(*[wide[c].values for c in wide.columns])
        rows.append(dict(metric=m, n_blocks=wide.shape[0], k_variants=wide.shape[1],
                         chi2=float(s.statistic), p=float(s.pvalue)))
    return pd.DataFrame(rows, columns=["metric", "n_blocks", "k_variants", "chi2", "p"])


def tradeoff(df, structure=("edge_f1", "pose_acc_bbox"), aesthetic=("aes_legacy_score", "aes_contrast", "aes_stroke_cv", "anime_aesthetic")):
    df = aggregate_units(df)
    rows = []
    for s in structure:
        for a in aesthetic:
            if s in df and a in df:
                x = df[[s, a]].dropna()
                if len(x) > 5 and x[s].nunique() > 1 and x[a].nunique() > 1:
                    r = stats.spearmanr(x[s], x[a])
                    rows.append(dict(structure=s, aesthetic=a, n=len(x), spearman_rho=float(r.statistic), p=float(r.pvalue)))
    return pd.DataFrame(rows, columns=["structure", "aesthetic", "n", "spearman_rho", "p"])


def aesthetic_weight_fit(per_image, ratings_csv, components=("aes_edge_density", "aes_stroke_cv", "aes_contrast", "aes_smoothness")):
    from scipy.optimize import nnls
    from sklearn.model_selection import KFold
    r = pd.read_csv(ratings_csv)
    d = per_image.merge(r, on="image")
    X = d[list(components)].values
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    y = d["rating"].values
    rhos = []
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        w, _ = nnls(X[tr], y[tr] - y[tr].mean())
        rhos.append(stats.spearmanr(X[te] @ w, y[te]).statistic)
    w, _ = nnls(X, y - y.mean())
    w = w / w.sum() if w.sum() > 0 else w
    legacy_rho = stats.spearmanr(d["aes_legacy_score"], y).statistic
    return dict(weights=dict(zip(components, w.round(4).tolist())), cv_spearman_mean=float(np.mean(rhos)),
                cv_spearman_std=float(np.std(rhos)), legacy_spearman=float(legacy_rho), n=len(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--reference", default="full")
    a = ap.parse_args()
    df = pd.read_csv(os.path.join(a.eval_dir, "per_image.csv"))
    summarize(df).to_csv(os.path.join(a.eval_dir, "summary.csv"), index=False)
    paired_tests(df, a.reference).to_csv(os.path.join(a.eval_dir, "paired_tests.csv"), index=False)
    friedman(df).to_csv(os.path.join(a.eval_dir, "friedman.csv"), index=False)
    tradeoff(df).to_csv(os.path.join(a.eval_dir, "tradeoff.csv"), index=False)
    print(summarize(df).T.to_string())


if __name__ == "__main__":
    main()

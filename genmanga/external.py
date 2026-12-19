# genmanga/external.py
import argparse
import os

import pandas as pd


def register(generations_csv, folder, variant, out_csv=None):
    df = pd.read_csv(generations_csv)
    base = df[df.variant == "full"].copy()
    rows = []
    for _, r in base.iterrows():
        stem = f"{r['case']}_p{r['panel']}_s{r['seed']}"
        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            p = os.path.join(folder, stem + ext)
            if os.path.exists(p):
                n = r.copy()
                n["variant"] = variant
                n["image"] = p
                n["meta"] = "{}"
                rows.append(n)
                break
    out = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    out.to_csv(out_csv or generations_csv, index=False)
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", required=True)
    ap.add_argument("--folder", required=True)
    ap.add_argument("--variant", required=True)
    a = ap.parse_args()
    print(register(a.generations, a.folder, a.variant))


if __name__ == "__main__":
    main()

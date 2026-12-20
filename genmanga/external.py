# genmanga/external.py
import argparse
import json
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


def export_tasks(cases_json, out_csv, seeds=(0, 1, 2), char_ref_dir=None):
    cases = json.load(open(cases_json, encoding="utf-8"))
    base = os.path.dirname(os.path.abspath(cases_json))
    refs = sorted(os.path.join(char_ref_dir, f) for f in os.listdir(char_ref_dir) if f.endswith(".png"))[:3] if char_ref_dir else []
    rows = []
    for c in cases:
        for k, p in enumerate(c["panels"]):
            for s in seeds:
                ref = p["reference"] if os.path.isabs(p["reference"]) else os.path.join(base, p["reference"])
                rows.append(dict(output_name=f"{c['id']}_p{k}_s{s}.png", case=c["id"], panel=k, seed=s,
                                 prompt=p["description"], dialogue=p.get("dialogue", ""), pose_reference=os.path.abspath(ref),
                                 character_images=";".join(os.path.abspath(r) for r in refs)))
    pd.DataFrame(rows).to_csv(out_csv, index=False)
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

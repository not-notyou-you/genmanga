# genmanga/strength.py
import csv
import gc
import json
import os
import time
from dataclasses import replace

from .config import GenConfig, save_environment
from .generate import LAYOUTS, VARIANTS, GenMangaPipeline, config_fingerprint, panel_size, size_matches


def _reusable(png, expected, fp):
    side = png[:-4] + ".json"
    if not (os.path.exists(png) and os.path.exists(side)):
        return False
    try:
        with open(side, encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return False
    return meta.get("fingerprint") == fp and size_matches(meta, expected)


def label(m):
    return f"strength_{m:.2f}"


def run(cases_json, out_dir, cfg: GenConfig, multipliers=(0.0, 0.25, 0.5, 0.75, 1.0, 1.25), case_ids=None,
        seeds=(0, 1), device=None, pose_detector=None, verbose=True):
    cases = json.load(open(cases_json, encoding="utf-8"))
    if case_ids:
        cases = [c for c in cases if c["id"] in case_ids]
    base = os.path.dirname(os.path.abspath(cases_json))
    cdir = os.path.join(out_dir, "_controls")
    os.makedirs(cdir, exist_ok=True)
    save_environment(os.path.join(out_dir, "environment.json"), cfg)
    fp = config_fingerprint(cfg)
    gm, rows, t0, made = None, [], time.time(), 0
    total = sum(len(c["panels"]) for c in cases) * len(multipliers) * len(seeds)
    try:
        for m in multipliers:
            name = label(m)
            vdir = os.path.join(out_dir, name)
            os.makedirs(vdir, exist_ok=True)
            for case in cases:
                layout = LAYOUTS[len(case["panels"])]
                for k, (pnl, box) in enumerate(zip(case["panels"], layout)):
                    ref_path = pnl["reference"] if os.path.isabs(pnl["reference"]) else os.path.join(base, pnl["reference"])
                    stem_c = f"{case['id']}_p{k}"
                    expected = panel_size(cfg, box)
                    todo = [s for s in seeds if not _reusable(os.path.join(vdir, f"{stem_c}_s{s}.png"), expected, fp)]
                    if todo:
                        if gm is None:
                            gm = GenMangaPipeline(cfg, device=device, pose_detector=pose_detector)
                        gm.cfg = replace(cfg, cn_scale_pose=cfg.cn_scale_pose * m, cn_scale_canny=cfg.cn_scale_canny * m)
                        variant = "full" if m > 0 else "full_no_cn"
                        results, ref, pose, canny = gm.panels(pnl["description"], ref_path, box, todo, variant)
                        ref.save(os.path.join(cdir, f"{stem_c}_ref.png"))
                        pose.save(os.path.join(cdir, f"{stem_c}_pose.png"))
                        canny.save(os.path.join(cdir, f"{stem_c}_canny.png"))
                        gm.extractor.masks[gm.extractor.last_key].save(os.path.join(cdir, f"{stem_c}_mask.png"))
                        for seed, img, meta in results:
                            path = os.path.join(vdir, f"{stem_c}_s{seed}.png")
                            img.save(path)
                            meta = dict(meta, multiplier=m, variant_spec=VARIANTS[variant], fingerprint=fp)
                            with open(path[:-4] + ".json", "w", encoding="utf-8") as f:
                                json.dump(meta, f)
                        made += len(results)
                    for s in seeds:
                        path = os.path.join(vdir, f"{stem_c}_s{s}.png")
                        rows.append(dict(case=case["id"], panel=k, seed=s, variant=name, image=path,
                                         reference=os.path.join(cdir, f"{stem_c}_ref.png"),
                                         canny=os.path.join(cdir, f"{stem_c}_canny.png"),
                                         prompt=pnl["description"], description=pnl["description"],
                                         meta=open(path[:-4] + ".json", encoding="utf-8").read()))
                    if verbose:
                        done = len(rows)
                        el = time.time() - t0
                        eta = el / made * (total - done) if made else 0
                        print(f"[{done}/{total}] {name} {stem_c} | {el / 60:.1f} mnt berjalan, sisa ~{eta / 60:.0f} mnt",
                              flush=True)
    finally:
        if gm is not None:
            gm.cfg = cfg
        del gm
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass
    with open(os.path.join(out_dir, "generations.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows

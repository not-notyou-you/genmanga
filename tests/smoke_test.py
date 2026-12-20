# tests/smoke_test.py
import json
from dataclasses import replace
import os
import random
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import make_tiny
import genmanga.generate as G
from genmanga.caption import caption_folder
from genmanga.config import GenConfig, PrepConfig, TrainConfig
from genmanga.data_prep import merge_datasets, run as prep, write_provenance
from genmanga.evaluate import PoseScorer, evaluate
from genmanga.select_checkpoint import select
from genmanga.stats import cross_panel_tests, friedman, paired_tests, summarize, tradeoff
from genmanga.train_lora import train


class FakeEmbedder:
    def _f(self, imgs):
        a = np.stack([np.asarray(i.convert("RGB").resize((8, 8))).flatten().astype(float) for i in imgs])
        a -= a.mean(1, keepdims=True)
        return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)

    dino_image = clip_image = _f

    def clip_text(self, texts):
        a = np.random.default_rng(0).normal(size=(len(texts), 192))
        return a / np.linalg.norm(a, axis=1, keepdims=True)


class FakePose:
    def __call__(self, img, **k):
        return img.convert("L").point(lambda v: 255 if v < 60 else 0).convert("RGB")


class FakeTagger:
    def __call__(self, img):
        return ["1boy", "black hair"] + random.sample(["smile", "sweat", "full body", "upper body", "from side"], 2)


def fake_lpips(a, b):
    return float(np.abs(np.asarray(a.resize((64, 64))).astype(float) - np.asarray(b.resize((64, 64)))).mean() / 255)


def fake_distribution(gen, ref):
    return dict(fid=np.nan, kid_mean=np.nan, kid_std=np.nan, n_gen=len(gen), n_ref=len(ref))


def main(style_src, char_src, work=None):
    random.seed(0)
    work = work or tempfile.mkdtemp(prefix="genmanga_smoke_")
    tiny = os.path.join(work, "tiny")
    make_tiny.main(tiny)

    prep(style_src, f"{work}/data/style", "gmstyle", "anime background scenery", PrepConfig(target_short_side=128))
    rep = prep(char_src, f"{work}/data/char", "gmchar", "1boy", PrepConfig(target_short_side=128))
    assert rep["n_train"] > 0 and rep["n_val"] > 0
    caption_folder(f"{work}/data/char", "gmchar", FakeTagger())

    t = dict(base_model=f"{tiny}/base", vae_model=f"{tiny}/vae", resolution=128, rank=4, alpha=4, max_train_steps=4,
             val_every=2, checkpoint_every=2, grad_accum=1, lr_warmup_steps=1, learning_rate=5e-2)
    s_style = train(f"{work}/data/style", f"{work}/lora_style", TrainConfig(**t))
    s_char = train(f"{work}/data/char", f"{work}/lora_char", TrainConfig(**{**t, "hflip": False}))
    again = train(f"{work}/data/char", f"{work}/lora_char", TrainConfig(**{**t, "hflip": False}))
    assert again["best_val_step"] == s_char["best_val_step"] and os.path.isdir(f"{work}/lora_char/checkpoint-2"), "rerun deleted checkpoints"
    try:
        train(f"{work}/data/char", f"{work}/lora_char", TrainConfig(**{**t, "hflip": False, "max_train_steps": 6}))
        raise AssertionError("config mismatch must not overwrite")
    except FileExistsError:
        pass
    assert write_provenance(char_src, f"{work}/data/char").shape[0] > 0
    assert merge_datasets({"style": f"{work}/data/style", "char": f"{work}/data/char"}, f"{work}/data/combined") > 0
    train(f"{work}/data/combined", f"{work}/lora_combined", TrainConfig(**{**t, "hflip": False}))
    assert s_char["unique_captions"] > 1

    g = GenConfig(base_model=f"{tiny}/base", vae_model=f"{tiny}/vae", controlnet_pose=f"{tiny}/cn_pose",
                  controlnet_canny=f"{tiny}/cn_canny", detailer_lora=f"{work}/lora_char/final", steps=4,
                  gen_area=128 * 128, min_gen_side=64)
    _, best = select(f"{work}/lora_char", f"{work}/data/char/val", "gmchar", ["standing", "jumping"], g,
                     FakeEmbedder(), size=(64, 64), out_csv=f"{work}/lora_char/checkpoint_selection.csv")
    assert os.path.isdir(best["best_path"])

    refs = sorted(f for f in os.listdir(char_src) if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp")))[:2]
    cases = [{"id": "c1", "panels": [{"description": "a boy spiking a ball", "reference": os.path.join(char_src, refs[0]), "dialogue": "Sekarang!"},
                                     {"description": "close-up face", "reference": os.path.join(char_src, refs[1]), "dialogue": ""},
                                     {"description": "landing", "reference": os.path.join(char_src, refs[0]), "dialogue": "Masuk!"}]}]
    json.dump(cases, open(f"{work}/cases.json", "w", encoding="utf-8"))
    g.style_lora_dir = f"{work}/lora_style/final"
    g.char_lora_dir = best["best_path"]
    g.combined_lora_dir = f"{work}/lora_combined/final"
    g.seeds = [0, 1]
    g.gen_batch = 2
    g.page_long_side = 256
    variants = ["base", "full", "base", "full_no_detail", "full_no_char", "full_no_style", "base_cn", "single_lora"]
    G.run_cases(f"{work}/cases.json", f"{work}/gen", g, list(dict.fromkeys(variants)), pose_detector=FakePose())
    first_base = np.asarray(Image.open(f"{work}/gen/base/c1_p0_s0.png"))
    G.run_cases(f"{work}/cases.json", f"{work}/gen_b", g, ["full", "base"], pose_detector=FakePose())
    assert np.array_equal(first_base, np.asarray(Image.open(f"{work}/gen_b/base/c1_p0_s0.png"))), "adapter leak"
    assert Image.open(f"{work}/gen/base/c1_p0_s0.png").size == G.panel_size(g, G.LAYOUTS[3][0])
    g_big = replace(g, gen_area=192 * 192)
    G.run_cases(f"{work}/cases.json", f"{work}/gen_b", g_big, ["base"], pose_detector=FakePose(), verbose=False)
    assert Image.open(f"{work}/gen_b/base/c1_p0_s0.png").size == G.panel_size(g_big, G.LAYOUTS[3][0]), "stale resume"
    assert min(G.panel_size(GenConfig(), G.LAYOUTS[3][0])) >= 512
    try:
        G.panel_size(replace(GenConfig(), gen_area=128 * 128), G.LAYOUTS[3][0])
        raise AssertionError("min_gen_side guard")
    except ValueError:
        pass
    full = np.asarray(Image.open(f"{work}/gen/full/c1_p0_s0.png")).astype(float)
    assert np.abs(full - first_base).mean() > 0, "LoRA had no effect"

    res, _, _, _ = evaluate(f"{work}/gen/generations.csv", f"{work}/data/char/val", f"{work}/data/style/val",
                            f"{work}/eval", pose_scorer=PoseScorer(model_complexity=1), embedder=FakeEmbedder(),
                            lpips_scorer=fake_lpips, distribution_fn=fake_distribution,
                            aesthetic_scorer=lambda imgs: np.linspace(0, 1, len(imgs)))
    assert "anime_aesthetic" in res
    single = res[res.variant == "single_lora"]
    assert len(single) and "gmchar, gmstyle" in pd.read_csv(f"{work}/gen/generations.csv").query("variant == 'single_lora'").prompt.iloc[0]
    cross = pd.read_csv(f"{work}/eval/cross_panel.csv")
    cross_panel_tests(cross)
    summarize(res)
    paired_tests(res, "full")
    friedman(res)
    tradeoff(res)
    from genmanga import story, strength
    synth = os.path.join(ROOT, "examples", "refs_synthetic")
    if os.path.isdir(synth):
        blank = lambda img, **k: Image.new("RGB", img.size)
        ex = G.ControlExtractor(GenConfig(), blank)
        sref = os.path.join(synth, sorted(os.listdir(synth))[0])
        _, spose, _ = ex(sref, (512, 768))
        assert ex.pose_source[ex.last_key] == "mediapipe" and not G.is_blank(spose), "pose fallback"
    from genmanga.sweep import summarize as sweep_summarize
    sw = pd.DataFrame(dict(canny_scale=[0.0, 0.3], char_weight=[1.0, 1.0], pose_acc_bbox=[70.0, 93.0],
                           pose_gen_detected=[0.7, 1.0], char_dino_sim=[0.6, 0.4], clip_score=[25.0, 20.0],
                           colorfulness=[30.0, 20.0]))
    assert sweep_summarize(sw)[1]["canny_scale"] == 0.3, "sweep must prefer pose when none reach the threshold"
    lib = os.path.join(ROOT, "examples", "pose_library")
    if os.path.isdir(lib):
        sres = story.run("PANEL: Raka melompat untuk smash | DIALOG: Sekarang!\nPANEL: Close-up wajah Raka | DIALOG: ここで決める！\n---\n"
                         "PANEL: The boy lands after the smash", lib, f"{work}/story", replace(g, seeds=[0]),
                         translator=None, pose_detector=FakePose())
        assert [p["pose"] for p in sres["plan"]] == ["jump_spike", "face", "land_squat"]
        assert all(os.path.exists(p) for p in sres["pages"])
    srows = strength.run(f"{work}/cases.json", f"{work}/strength", g, multipliers=(0.0, 1.0), seeds=(0,),
                         pose_detector=FakePose(), verbose=False)
    assert len(srows) == 2 * 3
    assert os.path.exists(f"{work}/gen/environment.json")
    print("SMOKE TEST PASSED", work)
    return work


if __name__ == "__main__":
    w = main(sys.argv[1], sys.argv[2])
    if "--keep" not in sys.argv:
        shutil.rmtree(w)

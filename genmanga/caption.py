# genmanga/caption.py
import argparse
import collections
import json
import os

import numpy as np
from PIL import Image


class WDTagger:
    def __init__(self, repo="SmilingWolf/wd-vit-tagger-v3", device=None, general_thr=0.35):
        import pandas as pd
        import timm
        import torch
        from huggingface_hub import hf_hub_download
        from timm.data import create_transform, resolve_data_config
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = timm.create_model(f"hf-hub:{repo}", pretrained=True).to(self.device).eval()
        self.transform = create_transform(**resolve_data_config(self.model.pretrained_cfg, model=self.model))
        tags = pd.read_csv(hf_hub_download(repo, "selected_tags.csv"))
        self.names = tags["name"].str.replace("_", " ").tolist()
        self.category = tags["category"].tolist()
        self.general_thr = general_thr

    def _square(self, img):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img).convert("RGB")
        s = max(img.size)
        canvas = Image.new("RGB", (s, s), (255, 255, 255))
        canvas.paste(img, ((s - img.width) // 2, (s - img.height) // 2))
        return canvas

    def __call__(self, img):
        x = self.transform(self._square(img)).unsqueeze(0)[:, [2, 1, 0]].to(self.device)
        with self.torch.no_grad():
            p = self.torch.sigmoid(self.model(x))[0].cpu().numpy()
        return [self.names[i] for i in np.argsort(-p) if self.category[i] == 0 and p[i] >= self.general_thr]


def caption_folder(data_dir, token, tagger, constant_ratio=0.8, max_tags=20, keep_always=()):
    files = []
    for split in ("train", "val"):
        d = os.path.join(data_dir, split)
        if os.path.isdir(d):
            files += [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".png")]
    tags = {f: tagger(Image.open(f)) for f in files}
    train_files = [f for f in files if os.sep + "train" + os.sep in f]
    freq = collections.Counter(t for f in train_files for t in set(tags[f]))
    n = max(len(train_files), 1)
    constant = sorted(t for t, c in freq.items() if c / n >= constant_ratio and t not in keep_always)
    for f in files:
        variable = [t for t in tags[f] if t not in constant][:max_tags]
        with open(os.path.splitext(f)[0] + ".txt", "w", encoding="utf-8") as fh:
            fh.write(", ".join([token] + variable))
    report = dict(token=token, n_images=len(files), constant_ratio=constant_ratio,
                  absorbed_by_token=constant, top_variable_tags=[t for t, _ in freq.most_common(40) if t not in constant][:25])
    with open(os.path.join(data_dir, "caption_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--token", required=True)
    ap.add_argument("--constant_ratio", type=float, default=0.8)
    a = ap.parse_args()
    print(json.dumps(caption_folder(a.data, a.token, WDTagger(), a.constant_ratio), indent=2))


if __name__ == "__main__":
    main()

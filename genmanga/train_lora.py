# genmanga/train_lora.py
import argparse
import csv
import json
import math
import os
import random
import re
import shutil
from contextlib import nullcontext
from dataclasses import asdict

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from .config import TrainConfig, save_config, save_environment, seed_everything


def runtime(mixed_precision):
    if torch.cuda.is_available():
        dtype = torch.float16 if mixed_precision == "fp16" else torch.bfloat16
        return "cuda", dtype
    return "cpu", torch.float32


def autocast(device, dtype):
    if device == "cuda":
        return torch.autocast("cuda", dtype=dtype)
    return nullcontext()


def read_folder(folder):
    items = []
    if not os.path.isdir(folder):
        return items
    for f in sorted(os.listdir(folder)):
        if f.lower().endswith(".png"):
            txt = os.path.join(folder, os.path.splitext(f)[0] + ".txt")
            cap = open(txt, encoding="utf-8", errors="replace").read().strip() if os.path.exists(txt) else ""
            items.append((os.path.join(folder, f), cap))
    return items


class LatentCache:
    def __init__(self, items, vae, resolution, device, with_flip):
        self.res = resolution
        self.scale = 2 ** (len(vae.config.block_out_channels) - 1)
        self.entries = []
        resize = transforms.Resize(resolution, interpolation=transforms.InterpolationMode.LANCZOS)
        norm = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
        for path, cap in items:
            img = resize(Image.open(path).convert("RGB"))
            w, h = img.size
            w8, h8 = w // self.scale * self.scale, h // self.scale * self.scale
            img = img.crop(((w - w8) // 2, (h - h8) // 2, (w - w8) // 2 + w8, (h - h8) // 2 + h8))
            views = [img] + ([img.transpose(Image.FLIP_LEFT_RIGHT)] if with_flip else [])
            lats = []
            for v in views:
                px = norm(v).unsqueeze(0).to(device, dtype=vae.dtype)
                with torch.no_grad():
                    d = vae.encode(px).latent_dist
                lats.append((d.mean.cpu(), d.std.cpu()))
            self.entries.append(dict(lats=lats, size=(h8, w8), caption=cap))

    def __len__(self):
        return len(self.entries)

    def get(self, i, train, scaling_factor):
        e = self.entries[i]
        view = random.randrange(len(e["lats"])) if train else 0
        mean, std = e["lats"][view]
        lat = mean + std * torch.randn_like(mean) if train else mean
        h8, w8 = e["size"]
        r = self.res // self.scale
        lh, lw = lat.shape[-2:]
        if train:
            top, left = random.randint(0, lh - r), random.randint(0, lw - r)
        else:
            top, left = (lh - r) // 2, (lw - r) // 2
        lat = lat[..., top:top + r, left:left + r] * scaling_factor
        time_ids = torch.tensor([[h8, w8, top * self.scale, left * self.scale, self.res, self.res]], dtype=torch.float32)
        return lat, time_ids, e["caption"]


@torch.no_grad()
def encode_captions(captions, tokenizers, text_encoders, device):
    out = {}
    for cap in sorted(set(captions)):
        embeds, pooled = [], None
        for tok, te in zip(tokenizers, text_encoders):
            ids = tok(cap, padding="max_length", max_length=tok.model_max_length,
                      truncation=True, return_tensors="pt").input_ids.to(device)
            o = te(ids, output_hidden_states=True)
            pooled = o[0]
            embeds.append(o.hidden_states[-2])
        out[cap] = (torch.cat(embeds, dim=-1).float().cpu(), pooled.float().cpu())
    return out


def compute_snr(scheduler, timesteps):
    ac = scheduler.alphas_cumprod.to(timesteps.device)[timesteps].float()
    return ac / (1 - ac)


def loss_fn(pred, target, timesteps, scheduler, snr_gamma):
    l = F.mse_loss(pred.float(), target.float(), reduction="none").mean(dim=[1, 2, 3])
    if snr_gamma and snr_gamma > 0:
        snr = compute_snr(scheduler, timesteps)
        l = l * torch.minimum(snr, torch.full_like(snr, snr_gamma)) / snr
    return l.mean()


def unet_forward(unet, x, t, emb, pooled, time_ids, dtype):
    return unet(x.to(dtype), t, encoder_hidden_states=emb.to(dtype),
                added_cond_kwargs={"text_embeds": pooled.to(dtype), "time_ids": time_ids.to(dtype)}).sample


@torch.no_grad()
def validation_loss(unet, scheduler, cache, cap_cache, sf, device, dtype, seed):
    if len(cache) == 0:
        return float("nan")
    was_training = unet.training
    unet.eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    total, n = 0.0, 0
    for i in range(len(cache)):
        lat, tid, cap = cache.get(i, False, sf)
        emb, pooled = cap_cache[cap]
        for t in (100, 300, 500, 700, 900):
            t = min(t, scheduler.config.num_train_timesteps - 1)
            noise = torch.randn(lat.shape, generator=g)
            tt = torch.tensor([t])
            noisy = scheduler.add_noise(lat, noise, tt)
            with autocast(device, dtype):
                pred = unet_forward(unet, noisy.to(device), tt.to(device), emb.to(device), pooled.to(device), tid.to(device), dtype)
            total += F.mse_loss(pred.float().cpu(), noise).item()
            n += 1
    unet.train(was_training)
    return total / n


def save_lora(unet, out_dir):
    from diffusers import StableDiffusionXLPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft.utils import get_peft_model_state_dict
    os.makedirs(out_dir, exist_ok=True)
    sd = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    StableDiffusionXLPipeline.save_lora_weights(out_dir, unet_lora_layers=sd, safe_serialization=True)


def bnb_adam_works():
    if not torch.cuda.is_available():
        return False
    try:
        import bitsandbytes as bnb
        p = torch.nn.Parameter(torch.ones(4096, device="cuda"))
        p.grad = torch.ones_like(p)
        opt = bnb.optim.AdamW8bit([p], lr=1e-3)
        opt.step()
        torch.cuda.synchronize()
        ok = bool(torch.isfinite(p).all()) and not torch.equal(p.detach(), torch.ones_like(p))
        del opt, p
        return ok
    except Exception:
        return False


def make_optimizer(params, cfg, device):
    cls = torch.optim.AdamW
    if cfg.use_8bit_adam and device == "cuda" and bnb_adam_works():
        import bitsandbytes as bnb
        cls = bnb.optim.AdamW8bit
    return cls(params, lr=cfg.learning_rate, betas=(cfg.adam_beta1, cfg.adam_beta2),
               weight_decay=cfg.adam_weight_decay, eps=cfg.adam_epsilon)


def finished_run(out_dir, cfg: TrainConfig):
    summ = os.path.join(out_dir, "summary.json")
    if not (os.path.isfile(summ) and os.path.isdir(os.path.join(out_dir, "final"))):
        return None
    try:
        with open(summ, encoding="utf-8") as f:
            s = json.load(f)
    except (OSError, ValueError):
        return None
    want = json.loads(json.dumps(asdict(cfg), default=str))
    return s if s.get("config") == want else None


def train(data_dir, out_dir, cfg: TrainConfig, overwrite=False):
    if not overwrite:
        done = finished_run(out_dir, cfg)
        if done is not None:
            print(f"{out_dir}: training dengan konfigurasi ini sudah selesai, dilewati (overwrite=True untuk mengulang)")
            return done
        if os.path.isdir(os.path.join(out_dir, "final")):
            raise FileExistsError(f"{out_dir} berisi hasil training dengan konfigurasi berbeda; "
                                  f"pindahkan foldernya atau panggil train(..., overwrite=True)")
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from diffusers.optimization import get_scheduler
    from diffusers.training_utils import cast_training_params
    from peft import LoraConfig
    from transformers import AutoTokenizer, CLIPTextModel, CLIPTextModelWithProjection

    seed_everything(cfg.seed)
    os.makedirs(out_dir, exist_ok=True)
    for d in os.listdir(out_dir):
        if re.fullmatch(r"checkpoint-\d+|best_val|final", d):
            shutil.rmtree(os.path.join(out_dir, d))
    save_config(cfg, os.path.join(out_dir, "train_config.json"))
    save_environment(os.path.join(out_dir, "environment.json"))
    device, dtype = runtime(cfg.mixed_precision)

    train_items = read_folder(os.path.join(data_dir, "train"))
    val_items = read_folder(os.path.join(data_dir, "val"))
    if not train_items:
        raise ValueError(f"no training images in {data_dir}/train")

    tok1 = AutoTokenizer.from_pretrained(cfg.base_model, subfolder="tokenizer", use_fast=False)
    tok2 = AutoTokenizer.from_pretrained(cfg.base_model, subfolder="tokenizer_2", use_fast=False)
    te1 = CLIPTextModel.from_pretrained(cfg.base_model, subfolder="text_encoder", torch_dtype=dtype).to(device)
    te2 = CLIPTextModelWithProjection.from_pretrained(cfg.base_model, subfolder="text_encoder_2", torch_dtype=dtype).to(device)
    cap_cache = encode_captions([c for _, c in train_items + val_items], [tok1, tok2], [te1, te2], device)
    del te1, te2

    vae_dtype = torch.float32 if device == "cpu" else dtype
    vae = AutoencoderKL.from_pretrained(cfg.vae_model, torch_dtype=vae_dtype).to(device)
    sf = vae.config.scaling_factor
    train_cache = LatentCache(train_items, vae, cfg.resolution, device, cfg.hflip)
    val_cache = LatentCache(val_items, vae, cfg.resolution, device, False)
    del vae
    if device == "cuda":
        torch.cuda.empty_cache()

    scheduler = DDPMScheduler.from_pretrained(cfg.base_model, subfolder="scheduler")
    unet = UNet2DConditionModel.from_pretrained(cfg.base_model, subfolder="unet", torch_dtype=dtype).to(device)
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=cfg.rank, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout,
                                init_lora_weights="gaussian", target_modules=list(cfg.target_modules)))
    cast_training_params(unet, dtype=torch.float32)
    if cfg.gradient_checkpointing:
        unet.enable_gradient_checkpointing()
    params = [p for p in unet.parameters() if p.requires_grad]
    optimizer = make_optimizer(params, cfg, device)
    lr_sched = get_scheduler(cfg.lr_scheduler, optimizer=optimizer,
                             num_warmup_steps=cfg.lr_warmup_steps, num_training_steps=cfg.max_train_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda" and dtype == torch.float16)

    log = open(os.path.join(out_dir, "log.csv"), "w", newline="", encoding="utf-8")
    writer = csv.writer(log)
    writer.writerow(["step", "train_loss", "val_loss", "lr", "grad_norm"])
    best_val, best_step = math.inf, -1
    order = []
    unet.train()
    for step in range(1, cfg.max_train_steps + 1):
        running = 0.0
        for _ in range(cfg.grad_accum):
            lats, tids, embs, pools = [], [], [], []
            for _ in range(cfg.batch_size):
                if not order:
                    order = random.sample(range(len(train_cache)), len(train_cache))
                lat, tid, cap = train_cache.get(order.pop(), True, sf)
                lats.append(lat)
                tids.append(tid)
                embs.append(cap_cache[cap][0])
                pools.append(cap_cache[cap][1])
            lat = torch.cat(lats).to(device)
            noise = torch.randn_like(lat)
            if cfg.noise_offset > 0:
                noise = noise + cfg.noise_offset * torch.randn(lat.shape[0], lat.shape[1], 1, 1, device=device)
            t = torch.randint(0, scheduler.config.num_train_timesteps, (lat.shape[0],), device=device).long()
            noisy = scheduler.add_noise(lat, noise, t)
            with autocast(device, dtype):
                pred = unet_forward(unet, noisy, t, torch.cat(embs).to(device), torch.cat(pools).to(device),
                                    torch.cat(tids).to(device), dtype)
            loss = loss_fn(pred, noise, t, scheduler, cfg.snr_gamma)
            scaler.scale(loss / cfg.grad_accum).backward()
            running += loss.item() / cfg.grad_accum
        scaler.unscale_(optimizer)
        gn = float(torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm))
        scaler.step(optimizer)
        scaler.update()
        lr_sched.step()
        optimizer.zero_grad(set_to_none=True)
        val = ""
        if step % cfg.val_every == 0 or step == cfg.max_train_steps:
            val = validation_loss(unet, scheduler, val_cache, cap_cache, sf, device, dtype, cfg.seed)
            if val < best_val:
                best_val, best_step = val, step
                save_lora(unet, os.path.join(out_dir, "best_val"))
        writer.writerow([step, f"{running:.6f}", f"{val:.6f}" if val != "" else "", f"{lr_sched.get_last_lr()[0]:.3e}", f"{gn:.4f}"])
        log.flush()
        if step % cfg.checkpoint_every == 0:
            save_lora(unet, os.path.join(out_dir, f"checkpoint-{step}"))
    save_lora(unet, os.path.join(out_dir, "final"))
    log.close()
    summary = dict(trainable_params=sum(p.numel() for p in params), n_train=len(train_items), n_val=len(val_items),
                   unique_captions=len(cap_cache), best_val_loss=best_val, best_val_step=best_step,
                   device=device, config=asdict(cfg))
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    del unet
    if device == "cuda":
        torch.cuda.empty_cache()
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--no_hflip", action="store_true")
    a = ap.parse_args()
    cfg = TrainConfig(max_train_steps=a.steps, hflip=not a.no_hflip)
    print(json.dumps(train(a.data, a.out, cfg), indent=2))


if __name__ == "__main__":
    main()

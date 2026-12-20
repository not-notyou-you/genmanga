# tests/make_tiny.py
import json
import os
import sys

import torch
from diffusers import AutoencoderKL, ControlNetModel, EulerDiscreteScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
from transformers.models.clip.tokenization_clip import bytes_to_unicode


def tokenizer(path):
    os.makedirs(path, exist_ok=True)
    chars = list(bytes_to_unicode().values())
    vocab = {}
    for c in chars:
        vocab[c] = len(vocab)
    for c in chars:
        vocab[c + "</w>"] = len(vocab)
    vocab["<|startoftext|>"] = len(vocab)
    vocab["<|endoftext|>"] = len(vocab)
    json.dump(vocab, open(os.path.join(path, "vocab.json"), "w", encoding="utf-8"))
    open(os.path.join(path, "merges.txt"), "w", encoding="utf-8").write("#version: 0.2\n")
    tok = CLIPTokenizer(os.path.join(path, "vocab.json"), os.path.join(path, "merges.txt"), pad_token="<|endoftext|>")
    tok.model_max_length = 77
    return tok


def main(out):
    torch.manual_seed(0)
    tok1 = tokenizer(os.path.join(out, "_tok1"))
    tok2 = tokenizer(os.path.join(out, "_tok2"))
    tcfg = dict(bos_token_id=tok1.bos_token_id, eos_token_id=tok1.eos_token_id, pad_token_id=tok1.pad_token_id,
                hidden_size=32, intermediate_size=37, layer_norm_eps=1e-5, num_attention_heads=4,
                num_hidden_layers=3, vocab_size=len(tok1), hidden_act="gelu", projection_dim=32)
    te1 = CLIPTextModel(CLIPTextConfig(**tcfg))
    te2 = CLIPTextModelWithProjection(CLIPTextConfig(**tcfg))
    unet = UNet2DConditionModel(
        block_out_channels=(32, 64), layers_per_block=1, sample_size=16, in_channels=4, out_channels=4,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"), up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        attention_head_dim=(2, 4), use_linear_projection=True, addition_embed_type="text_time",
        addition_time_embed_dim=8, transformer_layers_per_block=(1, 1),
        projection_class_embeddings_input_dim=6 * 8 + 32, cross_attention_dim=64, norm_num_groups=8)
    vae = AutoencoderKL(block_out_channels=[8, 8, 16, 16], in_channels=3, out_channels=3,
                        down_block_types=["DownEncoderBlock2D"] * 4, up_block_types=["UpDecoderBlock2D"] * 4,
                        latent_channels=4, norm_num_groups=8, sample_size=128)
    sched = EulerDiscreteScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
                                   timestep_spacing="leading", steps_offset=1)
    pipe = StableDiffusionXLPipeline(vae=vae, text_encoder=te1, text_encoder_2=te2, tokenizer=tok1, tokenizer_2=tok2,
                                     unet=unet, scheduler=sched, add_watermarker=False)
    pipe.save_pretrained(os.path.join(out, "base"))
    vae.save_pretrained(os.path.join(out, "vae"))
    for name in ("cn_pose", "cn_canny"):
        ControlNetModel.from_unet(unet, conditioning_channels=3).save_pretrained(os.path.join(out, name))
    print("tiny models at", out)


if __name__ == "__main__":
    main(sys.argv[1])

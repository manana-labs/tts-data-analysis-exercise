"""Minimal IndicF5 (F5-TTS Base) model: enough to compute the training loss and gradients."""
from pathlib import Path

import torch
from safetensors.torch import load_file

from .cfm import CFM
from .dit import DiT

SAMPLE_RATE = 24_000
HOP_LENGTH = 256
VOCAB_PATH = Path(__file__).with_name("vocab.txt")

# training maps these before splitting text into characters
_TEXT_TRANS = str.maketrans({";": ",", "“": '"', "”": '"', "‘": "'", "’": "'"})


def load_vocab(path=VOCAB_PATH) -> dict[str, int]:
    with open(path, encoding="utf-8") as f:
        return {line[:-1]: i for i, line in enumerate(f)}


def text_to_chars(text: str) -> list[str]:
    return list(text.translate(_TEXT_TRANS))


def load_model(ckpt_path, device="cpu", vocab_path=VOCAB_PATH) -> CFM:
    vocab = load_vocab(vocab_path)
    model = CFM(
        transformer=DiT(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4,
                        text_num_embeds=len(vocab), mel_dim=100),
        vocab_char_map=vocab,
        mel_spec_kwargs=dict(target_sample_rate=SAMPLE_RATE, hop_length=HOP_LENGTH),
    )
    sd = load_file(str(ckpt_path), device="cpu")
    # the released file bundles EMA weights + a vocoder; keep only the EMA transformer
    sd = {k.removeprefix("ema_model."): v for k, v in sd.items()
          if k.startswith("ema_model.transformer.")}
    res = model.load_state_dict(sd, strict=False)
    missing = [k for k in res.missing_keys if k.startswith("transformer.")]
    if missing or res.unexpected_keys:
        raise RuntimeError(f"checkpoint mismatch: missing {missing[:3]}, unexpected {res.unexpected_keys[:3]}")
    return model.to(device)

# Adapted from F5-TTS (https://github.com/SWivid/F5-TTS, MIT) as used by IndicF5; only the training loss is kept.
from __future__ import annotations

from random import random

import torch
import torch.nn.functional as F
from torch import nn

from .modules import MelSpec, lens_to_mask, list_str_to_idx, mask_from_frac_lengths


class CFM(nn.Module):
    """Conditional flow matching: predict the flow (mel - noise) on a masked span, given text + the rest of the mel."""

    def __init__(self, transformer: nn.Module, vocab_char_map: dict[str, int], audio_drop_prob=0.3,
                 cond_drop_prob=0.2, frac_lengths_mask=(0.7, 1.0), mel_spec_kwargs: dict = dict()):
        super().__init__()
        self.transformer = transformer
        self.vocab_char_map = vocab_char_map
        self.audio_drop_prob = audio_drop_prob
        self.cond_drop_prob = cond_drop_prob
        self.frac_lengths_mask = frac_lengths_mask
        self.mel_spec = MelSpec(**mel_spec_kwargs)
        self.num_channels = self.mel_spec.n_mel_channels

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, inp, text, *, lens=None, fixed: dict | None = None):
        """inp: mel (b n d) or wave (b nw); text: list of char lists.

        `fixed` pins any of time / x0 / frac_lengths / start_rand / drop_audio_cond / drop_text;
        anything not pinned is drawn at random, exactly as in training.
        Returns (loss, per_frame_loss b n, span_mask b n).
        """
        fixed = fixed or {}
        if inp.ndim == 2:
            inp = self.mel_spec(inp).permute(0, 2, 1)
        batch, seq_len, dtype, device = *inp.shape[:2], inp.dtype, self.device

        if isinstance(text, list):
            text = list_str_to_idx(text, self.vocab_char_map).to(device)
        if lens is None:
            lens = torch.full((batch,), seq_len, device=device)
        mask = lens_to_mask(lens, length=seq_len)

        # random span to infill: 70-100% of each clip
        frac_lengths = fixed.get("frac_lengths")
        if frac_lengths is None:
            frac_lengths = torch.zeros((batch,), device=device).float().uniform_(*self.frac_lengths_mask)
        span = mask_from_frac_lengths(lens, frac_lengths.to(device), start_rand=fixed.get("start_rand"))
        span &= mask

        x1 = inp
        x0 = fixed["x0"] if "x0" in fixed else torch.randn_like(x1)
        time = fixed.get("time")
        if time is None:
            time = torch.rand((batch,), dtype=dtype, device=device)
        t = time.unsqueeze(-1).unsqueeze(-1)
        phi = (1 - t) * x0 + t * x1
        flow = x1 - x0
        cond = torch.where(span[..., None], torch.zeros_like(x1), x1)

        if "drop_audio_cond" in fixed or "drop_text" in fixed:
            drop_audio_cond = fixed.get("drop_audio_cond", False)
            drop_text = fixed.get("drop_text", False)
        else:  # classifier-free guidance dropout, as in training
            drop_audio_cond = random() < self.audio_drop_prob
            drop_text = random() < self.cond_drop_prob
            drop_audio_cond = drop_audio_cond or drop_text

        # as in training, padding is not masked inside the transformer
        pred = self.transformer(x=phi, cond=cond, text=text, time=time,
                                drop_audio_cond=drop_audio_cond, drop_text=drop_text)
        frame_loss = F.mse_loss(pred, flow, reduction="none").mean(-1)  # b n
        return frame_loss[span].mean(), frame_loss.detach(), span

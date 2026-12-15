"""One pass over the dataset with the base IndicF5 model: training loss + gradient norm per batch.

No weights are updated, so every batch is measured against the same base model.
Batches are packed by audio frames as in training (--batch_frames), or hold a fixed
number of clips (--batch_size). Output is one CSV row per batch.

    python run.py --data_dir data/pa_1h --ckpt ckpt/pretrained_model.safetensors
    python run.py ... --batch_size 1 --n_draws 3 --per_layer
"""
import argparse
import csv
import json
import random
import time
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

import f5_model


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", required=True, help="folder with metadata.csv; filenames are relative to it")
    ap.add_argument("--ckpt", required=True, help="base model .safetensors")
    ap.add_argument("--out", default="outputs/grad_norms.csv")
    ap.add_argument("--batch_frames", type=int, default=3200,
                    help="mel frames per batch, packed like training (1 s ~ 94 frames)")
    ap.add_argument("--batch_size", type=int, default=None,
                    help="optional: a fixed number of clips per batch instead of --batch_frames")
    ap.add_argument("--n_draws", type=int, default=1,
                    help="repeat each batch with fresh noise/time/mask draws and report mean+std")
    ap.add_argument("--per_layer", action="store_true", help="also log grad norm per module group")
    ap.add_argument("--cfg_dropout", action="store_true",
                    help="keep training's random text/audio-condition dropout (off by default: adds noise)")
    ap.add_argument("--max_clips", type=int, default=None, help="only the first N clips (after shuffling)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    return ap.parse_args()


def load_rows(data_dir: Path, seed: int, max_clips):
    with open(data_dir / "metadata.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="|"))
    random.Random(seed).shuffle(rows)  # training batches mix speakers too
    return rows[:max_clips]


def frame_batches(rows, max_frames: int, seed: int, max_clips_per_batch=64):
    """Training's DynamicBatchSampler: sort by length, pack greedily up to max_frames, shuffle batches."""
    frames = lambda r: float(r["duration_s"]) * f5_model.SAMPLE_RATE / f5_model.HOP_LENGTH
    too_long = [r for r in rows if frames(r) > max_frames]
    if too_long:
        print(f"skipping {len(too_long)} clips longer than {max_frames} frames, as training does")
    batches, batch, used = [], [], 0.0
    for r in sorted((r for r in rows if frames(r) <= max_frames), key=frames):
        if batch and (used + frames(r) > max_frames or len(batch) >= max_clips_per_batch):
            batches.append(batch)
            batch, used = [], 0.0
        batch.append(r)
        used += frames(r)
    if batch:
        batches.append(batch)
    random.Random(seed).shuffle(batches)
    return batches


def load_mel(model, path: Path):
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(wav.mean(axis=1))
    if sr != f5_model.SAMPLE_RATE:
        wav = AF.resample(wav, sr, f5_model.SAMPLE_RATE)
    return model.mel_spec(wav[None])[0].T  # n d


def module_group(name: str) -> str:
    parts = name.split(".")
    if parts[1] == "transformer_blocks":
        return f"gn_block_{int(parts[2]):02d}"
    return f"gn_{parts[1]}" if parts[1] in ("text_embed", "input_embed", "time_embed") else "gn_out"


def grad_norms(model, per_layer: bool) -> dict:
    sq = {}
    for name, p in model.named_parameters():
        if p.grad is not None:
            key = module_group(name) if per_layer else "total"
            sq[key] = sq.get(key, 0.0) + p.grad.detach().float().pow(2).sum().item()
    out = {"grad_norm": sum(sq.values()) ** 0.5}
    if per_layer:
        out.update({k: v**0.5 for k, v in sorted(sq.items())})
    return out


def main():
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    data_dir, out = Path(args.data_dir), Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    model = f5_model.load_model(args.ckpt, device=args.device)
    model.train()  # dropout on, as in training
    vocab = model.vocab_char_map

    rows = load_rows(data_dir, args.seed, args.max_clips)
    if args.batch_size:
        batches = [rows[i : i + args.batch_size] for i in range(0, len(rows), args.batch_size)]
    else:
        batches = frame_batches(rows, args.batch_frames, args.seed)

    done, columns = set(), None
    if out.exists():  # resume: skip batches already written
        with open(out, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            done, columns = {r["filenames"] for r in reader}, reader.fieldnames
        print(f"resuming: {len(done)} batches already in {out}")
    out.with_suffix(".json").write_text(json.dumps(vars(args), indent=2))

    writer, fh = None, open(out, "a", newline="", encoding="utf-8")
    t_start, n_new = time.perf_counter(), 0
    for b, batch in enumerate(tqdm(batches, unit="batch")):
        key = ";".join(r["filename"] for r in batch)
        if key in done:
            continue

        mels = [load_mel(model, data_dir / r["filename"]) for r in batch]
        lens = torch.tensor([m.shape[0] for m in mels], device=args.device)
        mel = pad_sequence(mels, batch_first=True).to(args.device)
        chars = [f5_model.text_to_chars(r["transcript"]) for r in batch]
        fixed = {} if args.cfg_dropout else {"drop_audio_cond": False, "drop_text": False}

        draws, clip_losses = [], []
        for d in range(args.n_draws):
            # seeded by content, so a batch gets the same draws whatever the order or --max_clips
            s = zlib.crc32(f"{args.seed}:{d}:{key}".encode())
            torch.manual_seed(s)
            random.seed(s)
            model.zero_grad(set_to_none=True)
            loss, frame_loss, span = model(mel, text=chars, lens=lens, fixed=fixed)
            loss.backward()
            draws.append({"loss": loss.item(), **grad_norms(model, args.per_layer)})
            clip_losses.append([frame_loss[i][span[i]].mean().item() for i in range(len(batch))])

        mean = {k: float(np.mean([d[k] for d in draws])) for k in draws[0]}
        row = {
            "batch": b,
            "filenames": key,
            "speakers": ";".join(r["speaker"] for r in batch),
            "n_clips": len(batch),
            "audio_s": round(sum(float(r["duration_s"]) for r in batch), 3),
            "n_chars": sum(len(c) for c in chars),
            "n_unk_chars": sum(ch not in vocab for c in chars for ch in c),
            "loss": mean.pop("loss"),
            "loss_std": float(np.std([d["loss"] for d in draws])),
            "clip_losses": ";".join(f"{x:.5f}" for x in np.mean(clip_losses, axis=0)),
            "grad_norm": mean.pop("grad_norm"),
            "grad_norm_std": float(np.std([d["grad_norm"] for d in draws])),
            **mean,
        }
        if writer is None:
            if columns and columns != list(row):
                raise SystemExit(f"{out} was written with other flags (columns differ); use a new --out")
            writer = csv.DictWriter(fh, fieldnames=list(row))
            if not columns:
                writer.writeheader()
        writer.writerow(row)
        fh.flush()
        n_new += 1

    fh.close()
    if n_new:
        print(f"{n_new} batches in {time.perf_counter() - t_start:.0f}s -> {out}")


if __name__ == "__main__":
    main()

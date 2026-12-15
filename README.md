# TTS Data Analysis Exercise

## Problem statement

We are fine-tuning a Text-to-Speech (TTS) model for Indic languages. When we watch the training loss and grad norm plots, we see a lot of fluctuations and spikes.

Our hypothesis is that these come from outliers or erroneous samples in the training dataset, so we want to spend some time finding them.

In this exercise, we want you to build the muscle for using relevant tools of statistics in analysing audio data quality better.

## Content clipping

One effective way to track down these outliers is **content clipping**.

Do one pass over the data in batches, and log the gradient norm for each batch. Then look at the batches behind the gradient spikes and find the pattern in the audio samples that cause them.

> **Note:** the grad norm of a batch $B$ is the L2 norm of the gradient of the batch loss $\mathcal{L}_B$ with respect to all model parameters $\theta_1, \dots, \theta_N$ (all ~336M of them), flattened into one vector:
>
> $$\lVert g_B \rVert_2 = \sqrt{\sum_{i=1}^{N} \left( \frac{\partial \mathcal{L}_B}{\partial \theta_i} \right)^2}$$
>
> A large value means this batch would push the weights hard, i.e. the model finds it surprising.

You are free to try any technique you think is relevant:

- **Clustering** by speaker, by source recording (whether two samples were cut from the same original audio or different ones during dataset creation), by speaking rate, and so on.
- **Audio signal processing**, if you are comfortable dissecting the samples from that angle: SNR, loudness/intensity, pitch/frequency, pauses and voice activity, mel spectrogram and mel features.
- **Time-series analysis on the audio samples.**

Feel free to build a simple user interface for listening to the samples behind the gradient spikes.

> **Note on speaking rate (words/second):** different samples belong to different speakers, and each speaker can have their own speaking rate. The same speaker can also speak at different rates.

## What could the outliers be?

- Noise, reverb, uncleaned samples.
- Missing words in the transcript. Short interruptions from another speaker, like *oh*, *ji*, *haan*, are easy to miss when the dataset is transcribed.

> **Note:** audio datasets are a little tricky because there is no single way to say a sentence. There are many perfectly acceptable ways to say it, at different rates and in different tones, and that is natural diversity in the dataset. So an unusual but valid sample can also produce high gradients.

## Deliverables

1. The patterns you found in the samples behind the gradient spikes, and the types of outliers you mostly detected.
2. The improvement in the grad norm and loss curves after removing these outliers.
3. Documentation of the techniques you used, why you used them, and your insights.

## Dataset composition

### Frame batches

Our training batch size is **3200 frames**. Instead of batching a fixed number of audio samples, this TTS model batches by audio frames:

- Audio is sampled at 24 kHz, so 1 s = 24,000 audio samples.
- The mel spectrogram uses a window of 1024 and a hop of 256 samples, so 1 s ≈ 94 mel frames (one frame ≈ 10.7 ms).
- A batch of 3200 frames is ≈ 34 s of audio. With our clip lengths that is usually 2–3 clips; short clips pack up to ~10.

### Dataset

This is a small subset of our Punjabi dataset: **12 speakers, about 5 minutes each** (343 clips, 1 hour in total).

```bash
wget https://voice-assets.politech.beauty/tts-data-analysis-exercise/pa_1h.tar.gz
mkdir -p data && tar -xzf pa_1h.tar.gz -C data/    # -> data/pa_1h/{SUBSET.md, metadata.csv, wavs/}
```

`metadata.csv` is pipe-separated, with columns `filename|speaker|source_number|source_name|duration_s|transcript`. `source_number` identifies the original recording a clip was cut from.

See `data/pa_1h/SUBSET.md` for more about the subset, including clips, minutes and source recordings per speaker.

## Setup

### Base checkpoint

```bash
mkdir -p ckpt && wget -O ckpt/pretrained_model.safetensors https://voice-assets.politech.beauty/tts-data-analysis-exercise/pretrained_model.safetensors
```

### Environment

Python 3.10 or newer. A CPU is enough.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu   # on a GPU machine, install torch the usual way
pip install -r requirements.txt
```

## Script

`run.py` is a simplified version of our training script. It does a single pass over the data (forward and backward, without updating the weights) and logs the loss and grad norm for each batch.

```bash
python run.py --data_dir data/pa_1h --ckpt ckpt/pretrained_model.safetensors
# -> outputs/grad_norms.csv
```

By default, batches are packed by audio frames exactly as in training (`--batch_frames 3200`).

**Optional: batching by audio samples.** `--batch_size N` puts a fixed number of clips in each batch instead. `--batch_size 1` gives one grad norm per clip, which makes it easy to point at a single bad clip.

`--n_draws` repeats each batch with fresh random noise and reports the mean and std, because the loss is random even for the same samples. This is worth exploring further.

Run `python run.py -h` for the full list of arguments.

### How batches map to grad norms

Each row of `grad_norms.csv` is one batch, the equivalent of one optimizer step. The `filenames` column lists the clips in that batch (`;`-separated), and `clip_losses` gives each clip's own loss. So when you find a spike, you can trace it back to the clips that caused it.

An example output from a full pass with the default command is included in this repo as [`grad_norms.csv`](grad_norms.csv), if you want to start on the analysis before (or instead of) running the pass yourself.


## Compute specs

A pass over the 1-hour subset takes **about 17 minutes on a 16-thread CPU**. Expect roughly 45–90 minutes on a 4–8 core laptop. Peak memory is about 11.5 GB with the default frame batches, or about 9 GB with `--batch_size 1`, so 16 GB of RAM is comfortable. Try `--max_clips 20` first for a quick check.

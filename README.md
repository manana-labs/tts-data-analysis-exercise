# TTS Data Analysis Exercise

## Problem statement

Our goal is to fine-tune a Text-to-Speech (TTS) model for Indic languages. Data collection is largely automated, and with datasets spanning hundreds of hours, we need automated methods for quality control and curation.

Data quality is just as important as model architecture. Background noise, reverb, and music can become part of what the model learns to reproduce.

Transcript quality presents a subtler challenge. ASR models often miss short interjections (e.g., *haan*, *oh*, *yeah*) during overlapping conversations. When these words are present in the audio but missing from the transcript, the model may learn to generate them incorrectly or at random.

In short, garbage in, garbage out. Understanding the data distribution and identifying outliers is critical.

Your task: Build an automated system to identify outliers in TTS datasets. Consider the examples above, but also investigate other potential sources of data quality issues.

## Dataset

You are provided a toy Punjabi dataset containing **2 hours of speech from 12 speakers**, about 10 minutes each (629 clips).

Each sample is a short audio clip (3–30 s, 24 kHz WAV) paired with its text transcript. The transcripts were produced by an ASR model, not by human annotators, so they can contain mistakes.

The data has three levels:

- **Speaker:** one person's voice.
- **Source recording:** a full video the speaker appears in, such as an interview, a speech, a podcast, a lecture or a religious discourse. Each speaker has several sources (2–11 each, 75 in total).
- **Clip:** a segment cut from one source recording. Each source yields several clips.

Clips from the same source share recording conditions (microphone, room, background, the speaker's delivery that day), while clips from different sources of the same speaker can sound quite different.

Each clip has one row in `metadata.csv` (pipe-separated), with columns `filename|speaker|source_number|source_name|duration_s|transcript`. `source_number` identifies the source recording a clip was cut from. `SUBSET.md` lists clips, minutes and source recordings per speaker.

See [Setup](#setup) to download the data.

## Techniques for outlier detection

There are many techniques for outlier detection. You are free to try the ones below or any others you think could be useful:

1. **Clustering** by speaker, by source recording (whether two samples were cut from the same original audio or from different ones during dataset creation), by speaking rate, by speaker similarity (two samples from the same speaker can still differ in speaker similarity), and so on.

   > **Note on speaking rate (words/second):** different samples belong to different speakers, and each speaker can have their own speaking rate. The same speaker can also speak at different rates.

2. **Content clipping**, a gradient-based approach described [below](#content-clipping-optional).
3. **Audio signal processing**, if you are comfortable dissecting the samples from that angle: SNR, loudness/intensity, pitch/frequency, pauses and voice activity, [mel](https://en.wikipedia.org/wiki/Mel_scale) [spectrogram](https://en.wikipedia.org/wiki/Spectrogram) and mel features.
4. **Time-series analysis on the audio samples.**

## Deliverables

1. A dashboard or visualizer to debug and verify the results of your outlier detection: listen to the flagged samples and confirm whether each one is a genuine outlier, to assess whether your outlier detection technique is actually producing valid outliers.
2. Documentation of the techniques you used, why you used them, and your insights.

> **Important:** detecting outliers in audio datasets is tricky because there is no single way to say a sentence. There are many perfectly acceptable ways to say it, at different rates and in different tones, and that adds natural diversity to the dataset. An unusual but valid sample can look just like an outlier: it may stand out in a cluster, in signal features, or with a high gradient. So, verification is important.

## Content clipping (optional)

This is a state-of-the-art approach (as of December 2026) for improving the performance and stability of LLM post-training workflows. It uses gradient signals to identify problematic training examples and automatically diagnose, rewrite, or filter them, reducing the need for manual data curation. While the approach has been explored in the context of text data, its application to cleaning and curating audio samples remains largely unexplored. There may be an interesting workshop paper in investigating whether these ideas can be adapted to audio data.

Reference: https://arxiv.org/abs/2612.12169

**Details**

Here we detect outliers through the gradients of each batch of audio samples. During training, we pass the data to the model in batches, compute the loss for each batch, and then use that loss to compute the gradient for every model parameter.

These gradients give us useful insight into the outliers in the dataset: an abnormally high gradient spike means the model finds that batch surprising, or different from the rest of the data distribution.

The **grad norm** ([L2 norm](https://en.wikipedia.org/wiki/Norm_(mathematics)#Euclidean_norm) of the [gradient](https://en.wikipedia.org/wiki/Gradient)) expresses the gradients with respect to all ~336M model parameters as a single value.

> **Note:** the grad norm of a batch $B$ is the L2 norm of the gradient of the batch loss $\mathcal{L}_B$ with respect to all model parameters $\theta_1, \dots, \theta_N$, flattened into one vector:
>
> $$\lVert g_B \rVert_2 = \sqrt{\sum_{i=1}^{N} \left( \frac{\partial \mathcal{L}_B}{\partial \theta_i} \right)^2}$$

Log the grad norm together with the batch of audio samples it belongs to. Then listen to the samples behind the gradient spikes, note any pattern they share, and verify whether they really are outliers.

See [Setup](#setup) for the base checkpoint and environment.

### Script

`run.py` is a simplified version of our training script. It does a single pass over the data (forward and backward, without updating the weights) and logs the loss and grad norm for each batch.

```bash
python run.py --data_dir data/pa_2h --ckpt ckpt/pretrained_model.safetensors
# -> outputs/grad_norms.csv
```

#### Frame batches

By default, batches are packed by audio frames exactly as in training (`--batch_frames 3200`). Our training batch size is **3200 frames**: instead of batching a fixed number of audio samples, this TTS model batches by audio frames.

- Audio is sampled at 24 kHz, so 1 s = 24,000 audio samples.
- The mel spectrogram uses a window of 1024 and a hop of 256 samples, so 1 s ≈ 94 mel frames (one frame ≈ 10.7 ms).
- A batch of 3200 frames is ≈ 34 s of audio. With our clip lengths that is usually 2–3 clips; short clips pack up to ~10.

**Optional: batching by audio samples.** `--batch_size N` puts a fixed number of clips in each batch instead. `--batch_size 1` gives one grad norm per clip, which makes it easy to point at a single bad clip.

`--n_draws` repeats each batch with fresh random noise and reports the mean and std, because the loss is random even for the same samples. This is worth exploring further.

Run `python run.py -h` for the full list of arguments.

#### How batches map to grad norms

Each row of `grad_norms.csv` is one batch, the equivalent of one optimizer step. The `filenames` column lists the clips in that batch (`;`-separated), and `clip_losses` gives each clip's own loss. So when you find a spike, you can trace it back to the clips that caused it.

An example output from a full pass with the default command is included in this repo as [`grad_norms.csv`](grad_norms.csv), if you want to start on the analysis before (or instead of) running the pass yourself.

### Compute specs

A pass over the 2-hour subset takes **about 35 minutes on a 16-thread CPU**. Expect roughly 1.3 hours on a 8 core laptop. Peak memory is about 11.5 GB with the default frame batches, or about 9 GB with `--batch_size 1`, so 16 GB of RAM is comfortable. Try `--max_clips 20` first for a quick check.

## Setup

### Dataset

```bash
wget https://voice-assets-tts.s3.us-west-1.amazonaws.com/public/tts-data-analysis-exercise/pa_2h.tar.gz
mkdir -p data && tar -xzf pa_2h.tar.gz -C data/    # -> data/pa_2h/{SUBSET.md, metadata.csv, wavs/}
```

### Base checkpoint

Needed only for content clipping.

```bash
mkdir -p ckpt && wget -O ckpt/pretrained_model.safetensors https://voice-assets-tts.s3.us-west-1.amazonaws.com/public/tts-data-analysis-exercise/pretrained_model.safetensors
```

### Environment

Python 3.10 or newer. A CPU is enough.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu   # on a GPU machine, install torch the usual way
pip install -r requirements.txt
```

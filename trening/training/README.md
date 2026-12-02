# Training

Run everything from this folder:

```bash
cd training
uv sync --extra cu128
```

Order:

```text
combine dataset -> compute stats -> train DP -> train T2L
```

Stats are required. Use the stats file made from the same CSV you train on.

The autoencoder comes from [bluecodec](https://github.com/maxmelichov/blue-codec). If it uses edge padding,
set `"pad_mode": "replicate"` in `ae.encoder` / `ae.decoder` (default `"zeros"`).

## 1. Combine Dataset

Speaker/chapter tree:

```bash
uv run python combine_datasets.py \
  --spktree /path/to/speech_corpus \
  --splits train \
  --lang en \
  --output generated_audio/spktree.csv \
  --clean-output generated_audio/spktree_cleaned.csv
```

Single CSV:

```bash
uv run python combine_datasets.py \
  --csv /path/to/metadata.csv \
  --audio-dir /path/to/wavs \
  --speaker-id 1 \
  --lang he \
  --output generated_audio/my_voice.csv \
  --clean-output generated_audio/my_voice_cleaned.csv
```

Smoke test: add `--limit 32`.

## 2. Compute Stats

```bash
uv run python compute_latent_stats.py \
  --tts-json ../config/tts.json \
  --metadata generated_audio/spktree_cleaned.csv \
  --ae-ckpt ../pt_models/blue_codec.safetensors \
  --output runs/spktree/stats_multilingual.pt \
  --device cuda:0
```

`compute_latent_stats.py` will not overwrite an existing stats file unless you pass `--overwrite`.

## 3. Train DP

```bash
uv run python -m training.dp.cli \
  --config ../config/tts.json \
  --data generated_audio/spktree_cleaned.csv \
  --ae_checkpoint ../pt_models/blue_codec.safetensors \
  --stats_path runs/spktree/stats_multilingual.pt \
  --out runs/spktree/dp \
  --device cuda:0
```

## 4. Train T2L

```bash
uv run python -m training.t2l.cli \
  --config ../config/tts.json \
  --data generated_audio/spktree_cleaned.csv \
  --ae_checkpoint ../pt_models/blue_codec.safetensors \
  --stats_path runs/spktree/stats_multilingual.pt \
  --out runs/spktree/t2l \
  --device cuda:0
```

## 5. GRPO (optional)

FlowTTS-GRPO post-training of the T2L vector field (arXiv 2606.23190), rewarding speaker similarity, Parakeet Ultra WER and
DNSMOS. Only the vector field trains, so exported voices stay valid. Extra dependencies:
`uv pip install speechbrain speechmos onnxruntime-gpu==1.23.2 kestrel==0.9.1`. The WER reward (`--w_asr`) needs a `transcript`
column with each row's words; without one, pass `--w_asr 0` as below. The default ASR model is `moondream/parakeet-ultra` (or pass its local snapshot directory to
`--asr_model`). Each scoring worker transcribes a group at 16 kHz. WER tokenization ignores case and punctuation
and preserves Polish diacritics on both sides. `train_grpo(cfg, asr=...)` takes any other `(wav, sr, target, lang) -> error rate` callable, e.g. a phone
error rate against the IPA for a language without orthographic text.

With `torchrun --standalone --nproc_per_node=8 -m training.rl.cli`, each GPU runs its own rollouts and scorer.
DNSMOS evaluates the P.835 OVRL model on the local scoring GPU. Install the GPU ORT wheel in place of the CPU wheel.
Prompt and repeat counts are per rank. Gradients are averaged at every optimizer update and reward scales use
scores from the whole iteration. Only rank zero writes logs and checkpoints. For 32 samples per iteration across
eight GPUs use `--prompts_per_iter 1 --prompt_repeat 1 --G 4 --updates_per_iter 1`.

Hard cases (Sec 2.5): `--hard_frac` of the prompts get a word repeated 3-5 times (lwr), 2-3 words repeated 2-3 times
(smr) or the sentence said twice (gsr), at the same word positions in the IPA and the ASR text. Each rollout draws
5-8 steps with a 2-step SDE window starting at step 1-3.

The recipe used for BlueV3 v3.0.0 (checkpoint 701500): the 64M layout (`--config config/tts_st3.json` for the T2L
run and for RL; its `train.ema_decay` writes `<out>/ema/ckpt_step_N.pt`), RL started from that EMA checkpoint
(`--ckpt <out>/ema/ckpt_step_700000.pt` in place of the `--ckpt` line below), the ASR reward on (a `transcript`
column; drop `--w_asr 0`), plus `--iters 1500 --rollout_cfg 4 --hard_frac 0.33 --ref_max_frames 129
--dp_ref_max_frames 144 --score_workers 2`; the other options at their defaults. The CLI defaults
alone are the paper's setting (no CFG in the rollouts, 30% hard cases), not this recipe; prompts and references come
from your own `--data`, so a run reproduces the recipe, not the checkpoint.

```bash
uv run python -m training.rl.cli \
  --ckpt runs/spktree/t2l/ckpt_step_1000000.pt \
  --config ../config/tts.json \
  --data generated_audio/spktree_cleaned.csv \
  --ae_checkpoint ../pt_models/blue_codec.safetensors \
  --stats_path runs/spktree/stats_multilingual.pt \
  --dp_ckpt runs/spktree/dp/duration_predictor_final.pt \
  --out runs/spktree/grpo \
  --w_asr 0 \
  --device cuda:0
```

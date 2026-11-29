"""Main T2L `train` loop: data, SPFM, flow-matching loss, checkpointing, periodic inference."""

from __future__ import annotations

import os
import shutil
import time
import glob
import json
import contextlib
import functools
import numpy as np
import soundfile as sf
from typing import Optional

import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, WeightedRandomSampler, DistributedSampler
from torch.optim import AdamW
from tqdm import tqdm

from training.t2l.data_module import Text2LatentDataset, collate_text2latent
from training.data.audio_utils import codec_pcm16_mono
from training.data.text_vocab import normalize_text, text_to_indices_multilang, wrap_lang_tags
from training.utils import check_stats_provenance, compress_latents
from training.t2l.models.text_encoder import pack_context
from training.t2l.builders import build_models
from training.t2l.metryki import Metryki, params as count_params
from training.t2l.ema import ModelEMA, ema_checkpoint
from training.t2l.cfg_utils import (
    DistributedWeightedSampler,
    _latest_ckpt_in_dir,
    _validate_ttl_config,
    all_reduce_grads,
    average_weights,
    adamw_groups,
    build_constant_scheduler,
    BucketBatchSampler,
    StepProfiler,
    timed_batches,
    build_lr_scheduler,
    ddp_state_dict,
    seed_worker,
    unwrap_ddp,
)
from training.t2l.rsf import rsf_loss, rsf_negative_targets, silence_latent
from training.t2l.sampling import build_reference_only, build_reference_from_latents, sample_audio, set_audio_format
from training.t2l.spfm import spfm_forward_mask

# --- periodic checkpoint log phrases (Hebrew IPA + espeak for other langs) ---

_PHRASE_ROWS: list[tuple[str, str | None, str, list[str]]] = [
    (
        "he",
        None,
        "hebrew",
        [
            "ʃalˈom moʃˈe kˈaχa niʃmˈa hamˈodel heχadˈaʃ mˈa daʔtχˈa ?"
        ],
    ),
    (
        "en",
        "en-us",
        "english",
        [
            "Hello, how does the new model sound to you?"
        ],
    ),
    (
        "de",
        "de",
        "german",
        [
            "Hallo, wie klingt das neue Modell für dich?"
        ],
    ),
    (
        "it",
        "it",
        "italian",
        [
            "Ciao, come suona il nuovo modello per te?"
        ],
    ),
    (
        "es",
        "es",
        "spanish",
        [
            "Hola, ¿cómo suena el nuevo modelo para ti?"
        ],
    ),
]


def _phonemize_eval_with_espeak(espeak_lang: str, label: str, lines: list[str], affricate_ligatures: bool) -> list[str]:
    try:
        from phonemizer.backend import EspeakBackend
        from phonemizer.separator import Separator
        sep = Separator(phone="", word=" ", syllable="")
        backend = EspeakBackend(
            espeak_lang,
            preserve_punctuation=True,
            with_stress=True,
            language_switch="remove-flags",
        )
        return [normalize_text(s, affricate_ligatures=affricate_ligatures) for s in backend.phonemize(lines, separator=sep)]
    except Exception as e:  # noqa: BLE001
        print(f"[Inference] {label} phonemization failed: {e}")
        return []


def build_periodic_eval_phrases(affricate_ligatures: bool) -> list[tuple[str, str, list[str]]]:
    out: list[tuple[str, str, list[str]]] = []
    for lang, espeak, label, raw_lines in _PHRASE_ROWS:
        if espeak is None:
            out.append((lang, label, list(raw_lines)))
        else:
            out.append((lang, label, _phonemize_eval_with_espeak(espeak, label, raw_lines, affricate_ligatures)))
    return out


def train(
    metadata_path="generated_audio/combined_dataset_cleaned.csv",
    checkpoint_dir="checkpoints/text2latent",
    ae_checkpoint="checkpoints/ae/ae_latest.pt",
    stats_path="stats_multilingual.pt",
    config_path="configs/tts.json",
    max_steps=1_000_000,
    batch_size=14,
    lr=5e-4,
    Ke=None,
    puncond=None,
    device="cuda:1" if torch.cuda.is_available() else "cpu",
    finetune=False,
    accumulation_steps=1,
    resume_from=None,
    inference_ref_wav: Optional[str] = None,
    dp_checkpoint: str = "checkpoints/duration_predictor/duration_predictor_final.pt",
    avg_every: int = 0,
    batch_seconds: Optional[float] = None,
    num_workers: int = 4,
    profile: int = 0,
    latents_dir: Optional[str] = None,
    wandb_project: Optional[str] = None,
    wandb_name: Optional[str] = None,
    peak_tflops: float = 153.0,
    log_every: int = 10,
    compile_vf: bool = False,
    profile_kernels: int = 0,
    val_data=None,   # ścieżka CSV albo lista; pierwsza = „val”, kolejne = „val_<nazwa>” (bluetts_val_<nazwa>.csv)
    audio_history_only=False,
    text_audio_history=False,
):
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")   # gloo: próby na CPU
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        if rank == 0:
            print(f"Initialized DDP on Rank {rank}")
    else:
        rank = 0
        local_rank = 0
        if isinstance(device, str):
            device = torch.device(device)
        print(f"Running on single device {device} (No DDP env found)")

    if rank == 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
        log_dir = os.path.join(checkpoint_dir, "logs")
        os.makedirs(log_dir, exist_ok=True)
        print(f"Initializing training on {device}...")
        print(f"checkpoint_dir={checkpoint_dir}")
        if resume_from:
            print(f"resume_from={resume_from} (used if no ckpt in checkpoint_dir)")
    else:
        log_dir = os.path.join(checkpoint_dir, "logs")

    if finetune:
        lr = 2.5e-4
        spfm_start_override = 10_000
        if rank == 0:
            print(f"[Finetune Mode] lr={lr}, SPFM warm-up offset={spfm_start_override} steps (after resume)")
    else:
        spfm_start_override = None

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, 'r', encoding="utf-8") as f:
        full_config = json.load(f)
    ttl_cfg = full_config["ttl"]
    ae_cfg_json = full_config.get("ae", {})
    affricate_ligatures = bool(full_config.get("affricate_ligatures", False))
    lang_tags = bool(full_config.get("lang_tags", False))
    # Limity długości klipów (sekcja "data" konfiguracji; domyślnie jak w oryginale: 20 s i 300 znaków)
    data_limits = full_config.get("data", {})
    max_wav_sec = float(data_limits.get("max_wav_sec", 20))
    max_text_len = int(data_limits.get("max_text_len", 300))
    eval_phrases = [str(s) for s in full_config.get("eval_phrases", [])]

    _validate_ttl_config(ttl_cfg)

    latent_dim = ttl_cfg["latent_dim"]
    chunk_compress_factor = ttl_cfg["chunk_compress_factor"]
    cfg_Ke = ttl_cfg["batch_expander"]["n_batch_expand"]
    Ke = Ke if Ke is not None else cfg_Ke

    normalizer_scale = ttl_cfg["normalizer"]["scale"]
    sigma_min = ttl_cfg["flow_matching"]["sig_min"]

    # ttl.train (optional): AdamW weight decay and the steps at which the lr is halved
    train_cfg = ttl_cfg.get("train", {})
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    # "constant": stałe tempo po rozgrzewce (warmup_steps); "multistep" (oryginał): połowienie w lr_milestones
    lr_schedule = str(train_cfg.get("lr_schedule", "multistep"))
    # krok, od którego działa SPFM (oryginał: 40 000 na sztywno w spfm.py)
    if spfm_start_override is None and "spfm_start" in train_cfg:
        spfm_start_override = int(train_cfg["spfm_start"])
    if not train_cfg.get("spfm_enabled", True):   # SPFM wyłączone: próg poza zasięgiem treningu
        spfm_start_override = 10**12
        if rank == 0:
            print("[SPFM] wyłączone (ttl.train.spfm_enabled = false)")
    warmup_steps = int(train_cfg.get("warmup_steps", 0))
    if "lr" in train_cfg and not finetune: lr = float(train_cfg["lr"])
    save_every = int(train_cfg.get("save_every", 1000))            # kroki między punktami kontrolnymi (i próbkami)
    latest_every = int(train_cfg.get("latest_every", 0))           # ckpt_latest.pt (nadpisywany, do wznawiania); 0 = wyłączony
    # Mieszana precyzja: "bf16" = autocast bfloat16 dla enkoderów tekstu/wzorca i pola wektorowego (strata w float32)
    amp_dtype = {"bf16": torch.bfloat16, "none": None}[str(train_cfg.get("amp", "none"))]
    # set_seed() włącza deterministyczne sploty cuDNN, a te mają wolne przejście wstecz (zwłaszcza sploty
    # wgłębne z dylatacją). Domyślnie wyłączone; true przywraca zachowanie oryginału (powtarzalność co do bitu).
    torch.backends.cudnn.deterministic = bool(train_cfg.get("cudnn_deterministic", False))
    # Partie po długości: budżet łącznej dopełnionej długości na kartę (s, przed powtórzeniem Ke); 0 = stała partia
    if batch_seconds is None:
        batch_seconds = float(train_cfg.get("batch_seconds", 0))
    max_batch = int(train_cfg.get("max_batch", 64))
    keep_checkpoints = int(train_cfg.get("keep_checkpoints", 0))   # 0 = trzymaj wszystkie
    # kamienie milowe: co tyle kroków punkt kontrolny trafia też do kamienie/ i nie jest kasowany; 0 = wyłączone
    milestone_every = int(train_cfg.get("milestone_every", 0))
    val_every = int(train_cfg.get("val_every", save_every))        # co ile kroków strata walidacyjna (z --val_data)
    lr_milestones = [int(m) for m in train_cfg.get("lr_milestones", [300_000, 600_000])]
    ema_decay = float(train_cfg.get("ema_decay", 0.0))  # 0 = no EMA

    um_cfg = ttl_cfg["uncond_masker"]
    prob_both_uncond = um_cfg["prob_both_uncond"]
    prob_text_uncond = um_cfg["prob_text_uncond"]
    if puncond is None:
        puncond = prob_both_uncond + prob_text_uncond

    # RobustSpeechFlow (arXiv 2605.22083, training/t2l/rsf.py): plain flow matching until start_step.
    rsf_cfg = ttl_cfg.get("rsf", {})
    rsf_enabled = rsf_cfg.get("enabled", False)
    rsf_start_step = rsf_cfg.get("start_step", 0)
    rsf_z_sil = None

    if rank == 0:
        print(
            f"\n{'=' * 60}\nTTL: config={config_path!r} | latent_dim={latent_dim} | "
            f"ccf={chunk_compress_factor} | Ke={Ke} (config {cfg_Ke}) | "
            f"normalizer={normalizer_scale} | sig_min={sigma_min}\n"
            f"  uncond: prob_both={prob_both_uncond} prob_text={prob_text_uncond} total_puncond={puncond}\n"
            f"  optim: lr={lr} weight_decay={weight_decay} schedule={lr_schedule} "
            f"{('warmup=' + str(warmup_steps)) if lr_schedule == 'constant' else ('lr_milestones=' + str(lr_milestones) + ' (gamma 0.5)')}\n"
            f"  lang_tags={lang_tags}\n"
            f"{'=' * 60}\n"
        )

    if not os.path.exists(stats_path):
        if rank == 0:
            print(f"Error: Stats file {stats_path} not found. Run latent stats (e.g. compute_latent_stats) first.")
        return

    stats = torch.load(stats_path, map_location=device)
    if "mean" in stats and stats["mean"].dim() == 3:
        mean, std = stats["mean"].to(device), stats["std"].to(device)
    else:
        mean, std = stats['mean'].to(device).view(1, -1, 1), stats['std'].to(device).view(1, -1, 1)

    # Optional reference audio for multi-language logging inference (Voice 1). Set
    # --inference_ref_wav or the T2L_INFERENCE_REF_WAV environment variable.
    ref_wav_path_v1 = (inference_ref_wav or os.environ.get("T2L_INFERENCE_REF_WAV") or "").strip()
    ref_wav_torch_v1 = None
    if ref_wav_path_v1:
        if os.path.exists(ref_wav_path_v1):
            print(f"Loading inference reference for Voice 1 from {ref_wav_path_v1}")
            ref_wav_np, sr = sf.read(ref_wav_path_v1, dtype="float32", always_2d=True)
            ref_wav_torch_v1 = codec_pcm16_mono(torch.from_numpy(ref_wav_np), sr,
                                               ae_cfg_json.get("sample_rate", 44100)).to(device)[None]
        else:
            print(f"Warning: Inference reference for Voice 1 {ref_wav_path_v1} not found.")
            ref_wav_torch_v1 = None

    ae_sample_rate = ae_cfg_json.get('sample_rate', 44100)
    set_audio_format(ae_sample_rate, ae_cfg_json.get('encoder', {}).get('spec_processor', {}).get('hop_length', 512))

    text_encoder, reference_encoder, vf_estimator, uncond_params, dp_model, ae_encoder, ae_decoder, mel_spec, hop_length = build_models(
        ttl_cfg, ae_cfg_json, ae_sample_rate, device, dp_ckpt_path=dp_checkpoint, dp_cfg=full_config.get("dp", {})
    )

    if os.path.exists(ae_checkpoint):
        if ae_checkpoint.endswith(".safetensors"):
            from safetensors.torch import load_file
            ckpt = load_file(ae_checkpoint, device="cpu")
        else:
            ckpt = torch.load(ae_checkpoint, map_location='cpu')
        if "encoder" in ckpt:
            ae_encoder.load_state_dict(ckpt["encoder"], strict=False)
        elif "state_dict" in ckpt:
            ae_encoder.load_state_dict(ckpt["state_dict"], strict=False)
        elif any(k.startswith("encoder.") for k in ckpt.keys()):
            ae_encoder.load_state_dict(
                {k.removeprefix("encoder."): v for k, v in ckpt.items() if k.startswith("encoder.")},
                strict=False,
            )
        else:
            ae_encoder.load_state_dict(ckpt, strict=False)
        if "decoder" in ckpt:
            if isinstance(ckpt.get("ae_config"), dict) and "decoder" in ckpt["ae_config"]:
                from bluecodec.autoencoder.latent_decoder import LatentDecoder1D
                ae_decoder = LatentDecoder1D(cfg=dict(ckpt["ae_config"]["decoder"])).to(device)
            ae_decoder.load_state_dict(ckpt["decoder"], strict=False)
        elif any(k.startswith("decoder.") for k in ckpt.keys()):
            ae_decoder.load_state_dict(
                {k.removeprefix("decoder."): v for k, v in ckpt.items() if k.startswith("decoder.")},
                strict=False,
            )

    ae_encoder.eval().requires_grad_(False)
    print(check_stats_provenance(stats, ae_encoder.state_dict()))
    ae_decoder.eval().requires_grad_(False)
    mel_spec.eval()

    u_text, u_ref = uncond_params.u_text, uncond_params.u_ref
    u_key = getattr(uncond_params, "u_key", None)
    shared_key = text_encoder.speech_prompted_text_encoder.style_key is not None
    # used outside any DDP forward: gradients averaged across ranks by hand
    uncond_tokens = [p for p in (u_text, u_ref, u_key) if p is not None]

    latest_ckpt = _latest_ckpt_in_dir(checkpoint_dir)
    if latest_ckpt is None and resume_from:
        latest_ckpt = resume_from if os.path.isfile(resume_from) else _latest_ckpt_in_dir(resume_from)
        if latest_ckpt is None:
            raise FileNotFoundError(f"No checkpoint found at --resume_from {resume_from}")
        if latest_ckpt is not None and rank == 0:
            print(
                f"No ckpt in checkpoint_dir; loading weights from resume_from: {latest_ckpt}"
            )

    history_frames = text_encoder.history_frames
    context_chars = text_encoder.context_chars
    checkpoint = torch.load(latest_ckpt, map_location=device) if latest_ckpt else {}
    if not (audio_history_only or text_audio_history):
        audio_history_only = checkpoint.get("audio_history_only", False)
        text_audio_history = checkpoint.get("text_audio_history", False)
    if audio_history_only or text_audio_history:
        if not history_frames:
            raise ValueError("Audio history requires ttl.text_encoder.history_frames > 0")
        if rank == 0:
            print("Conditioning: target text + previous text and audio" if text_audio_history
                  else "Conditioning: target text + previous audio only")
    freeze_reference = bool(context_chars and latest_ckpt and checkpoint.get("freeze_reference", True))
    if freeze_reference:
        reference_encoder.requires_grad_(False)
    # The projected style key is shared by the text encoder and the VF.
    params = list({id(p): p for m in (text_encoder, reference_encoder, vf_estimator, uncond_params)
                   for p in m.parameters() if p.requires_grad}.values())
    optimizer = AdamW(adamw_groups(params, weight_decay, uncond_tokens), lr=lr, fused=device.type == "cuda")

    global_step = 0
    scheduler_state = None
    if latest_ckpt is not None:
        print(f"Resuming from {latest_ckpt}")
        shapes_changed = False
        for mod, name in [(vf_estimator, 'vf_estimator'), (text_encoder, 'text_encoder')]:
            if name in checkpoint:
                model_state, ckpt_state = mod.state_dict(), checkpoint[name]
                filtered_state = {}
                for k, v in ckpt_state.items():
                    if k in model_state and v.shape != model_state[k].shape:
                        if "char_embedder.weight" in k and v.shape[0] > model_state[k].shape[0]:
                            filtered_state[k] = v[:model_state[k].shape[0], :]
                        else:
                            shapes_changed = True
                        continue
                    filtered_state[k] = v
                mod.load_state_dict(filtered_state, strict=False)
        if 'reference_encoder' in checkpoint: reference_encoder.load_state_dict(checkpoint['reference_encoder'], strict=False)
        if 'u_text' in checkpoint: u_text.data = checkpoint['u_text']
        if 'u_ref' in checkpoint: u_ref.data = checkpoint['u_ref']
        # the loads above are non-strict: refuse a style-key layout that differs from the config
        if "context_roles.weight" in checkpoint["text_encoder"] and not context_chars:
            raise ValueError("This checkpoint requires ttl.text_encoder.context_chars > 0")
        if any(k.startswith("history_projection.") for k in checkpoint["text_encoder"]) and not history_frames:
            raise ValueError("This checkpoint requires ttl.text_encoder.history_frames")
        ck_shared = 'speech_prompted_text_encoder.style_key' in checkpoint.get('text_encoder', {})
        ck_ukey = checkpoint.get('u_key') is not None
        if (ck_shared, ck_ukey) != (shared_key, u_key is not None):
            raise RuntimeError(
                f"{latest_ckpt}: style-key layout projected={ck_shared} u_key={ck_ukey}, but the config has "
                f"style_key_mode projected={shared_key} style_key_uncond={u_key is not None}")
        if shared_key or u_key is not None:
            missing = [k for m, n in ((text_encoder, 'text_encoder'), (vf_estimator, 'vf_estimator'))
                       for k in m.state_dict() if k not in checkpoint.get(n, {})
                       and not (finetune and (k == "context_roles.weight" or k.startswith("history_projection.")))]
            if missing or shapes_changed:
                raise RuntimeError(f"{latest_ckpt}: incomplete checkpoint for this config (missing {missing[:8]}, "
                                   f"shapes_changed={shapes_changed})")
            if u_key is not None:
                u_key.data.copy_(checkpoint['u_key'])

        optimizer = AdamW(adamw_groups(params, weight_decay, uncond_tokens), lr=lr, fused=device.type == "cuda")
        if 'optimizer' in checkpoint and not (finetune or shapes_changed):
            try:
                optimizer.load_state_dict(checkpoint['optimizer'])
                for pg, wd in zip(optimizer.param_groups, (weight_decay, 0.0)):
                    pg['weight_decay'] = wd  # the config, not the saved state, sets it
            except Exception as e:
                if rank == 0:
                    print(f"Warning: Failed to load optimizer state: {e}")
        elif 'optimizer' in checkpoint and finetune and rank == 0:
            print(f"Finetune mode: Skipping optimizer state load to use fresh lr={lr}")
        elif 'optimizer' in checkpoint and shapes_changed and rank == 0:
            print("Warning: Model shapes changed. Skipping optimizer state load.")
        if 'global_step' in checkpoint:
            global_step = checkpoint['global_step']
            if finetune and spfm_start_override is not None:
                spfm_start_override = global_step + spfm_start_override
                if rank == 0:
                    print(
                        f"Finetune: SPFM from global_step >= {spfm_start_override} "
                        f"(resume step was {global_step})"
                    )
        if 'scheduler' in checkpoint and not shapes_changed: scheduler_state = checkpoint['scheduler']

    if lr_schedule == "constant":
        scheduler = build_constant_scheduler(optimizer, lr, warmup_steps, global_step)
    elif lr_schedule == "multistep":
        scheduler = build_lr_scheduler(optimizer, lr, lr_milestones, global_step, scheduler_state, finetune)
    else:
        raise ValueError(f"ttl.train.lr_schedule: nieznany harmonogram {lr_schedule!r} (constant albo multistep)")
    if rank == 0:
        n_decay = sum(p.numel() for p in optimizer.param_groups[0]['params'])
        print(f"[optim] AdamW lr {lr}, weight decay {weight_decay} na {n_decay / 1e6:.1f}M parametrów (bez biasów, norm i tokenów CFG); "
              f"harmonogram {lr_schedule}" + (f", rozgrzewka {warmup_steps} kroków" if lr_schedule == 'constant' else f", połowienie w {lr_milestones}"))

    # EMA on rank 0 only: DDP keeps every rank's weights identical. The CFG tokens (u_text/u_ref/u_key) are
    # averaged too, so an EMA checkpoint never pairs EMA weights with the live tokens. An older ckpt['ema']
    # without 'uncond' leaves their shadows at the resumed tokens.
    ema = None
    if ema_decay > 0 and rank == 0:
        ema = ModelEMA([("vf_estimator", vf_estimator), ("text_encoder", text_encoder),
                        ("reference_encoder", reference_encoder), ("uncond", uncond_params)], decay=ema_decay)
        if latest_ckpt is not None and "ema" in checkpoint:
            n_loaded = ema.load_state_dicts(checkpoint["ema"])
            print(f"[EMA] decay {ema_decay}: restored {n_loaded} tensors (updates={ema.updates})")
        else:
            print(f"[EMA] decay {ema_decay}: initialised {len(ema.params)} tensors from the current weights")

    # --avg_every: bez DDP. Każda karta trenuje własną kopię na swojej części danych, a co avg_every kroków
    # optymalizatora kopie są uśredniane jednym przesłaniem (na rigu DDP dławi się na PCIe).
    avg_mode = avg_every > 0 and dist.is_initialized() and dist.get_world_size() > 1
    avg_modules = [text_encoder, reference_encoder, vf_estimator, uncond_params]
    if avg_mode:
        average_weights(avg_modules, from_rank0=True)   # wspólny punkt startu
        if ema is not None:
            # EMA aktualizowana tylko po uśrednieniu: to samo okno czasowe przy avg_every razy rzadszych aktualizacjach
            ema.decay = ema_decay ** avg_every
        if rank == 0:
            print(f"[avg] uśrednianie wag co {avg_every} kroków na {dist.get_world_size()} kartach, bez DDP")
    elif dist.is_initialized():
        text_encoder = DDP(text_encoder, device_ids=[local_rank], find_unused_parameters=True)
        if not freeze_reference:
            reference_encoder = DDP(reference_encoder, device_ids=[local_rank], find_unused_parameters=True)
        vf_estimator = DDP(vf_estimator, device_ids=[local_rank], find_unused_parameters=True)
        uncond_params = DDP(uncond_params, device_ids=[local_rank], find_unused_parameters=True)

    val_z_ref = None
    val_ref_enc_mask = None
    val_wavs = None
    val_text_ids = None
    val_text_masks = None
    val_ref_wavs = None
    val_ref_lengths = None
    
    # Dataset
    dataset = Text2LatentDataset(
        metadata_path, 
        sample_rate=ae_sample_rate,
        max_wav_len=int(ae_sample_rate * max_wav_sec),
        max_text_len=max_text_len,
        affricate_ligatures=affricate_ligatures,
        lang_tags=lang_tags,
        latents_dir=latents_dir,
        context_chars=context_chars, history_frames=history_frames, audio_history_only=audio_history_only,
        text_audio_history=text_audio_history, latent_hop=hop_length * chunk_compress_factor,
    )
    if history_frames and not dataset.df.previous_audio.notna().any():
        raise ValueError("No consecutive audio targets in training manifest")
    if text_audio_history and ("left_context" not in dataset.df or not (
        dataset.df.previous_audio.notna() & dataset.df.left_context.fillna("").str.strip().ne("")
    ).any()):
        raise ValueError("--text_audio_history requires previous audio paired with nonempty left_context")
    if context_chars and not audio_history_only and not any(
        dataset.df[c].fillna("").astype(str).str.strip().ne("").any()
        for c in ("left_context", "right_context") if c in dataset.df
    ):
        raise ValueError("Context training requires aligned targets with left_context or right_context")
    if rank == 0:
        print(f"Dataset loaded with {len(dataset)} samples.")
    if latents_dir:
        # latenty muszą pochodzić z tego samego enkodera co statystyki i kodek w tym przebiegu
        from training.utils import encoder_fingerprint
        _fp = encoder_fingerprint(ae_encoder.state_dict())[:12]
        if dataset.lat_meta.get("odcisk_enkodera") != _fp:
            raise SystemExit(f"{latents_dir}: latenty z enkodera {dataset.lat_meta.get('odcisk_enkodera')}, "
                             f"a --ae_checkpoint ma {_fp}. Policz latenty od nowa (policz_latenty.py).")
        if rank == 0:
            print(f"[latenty] gotowe latenty z {latents_dir} (enkoder {_fp}); kodek nie liczy ich w kroku")

    walidacje = []   # [(prefiks metryk, Walidacja)]
    if val_data:
        from training.t2l.walidacja import Walidacja
        if avg_every > 0 and val_every % avg_every != 0:
            raise SystemExit(f"ttl.train.val_every ({val_every}) musi być wielokrotnością --avg_every ({avg_every}): "
                             "walidacja liczy się wtedy, gdy wagi kart są właśnie uśrednione")
        for _nr, _sciezka in enumerate([val_data] if isinstance(val_data, str) else list(val_data)):
            _stem = os.path.splitext(os.path.basename(_sciezka))[0]
            _prefiks = "val" if _nr == 0 else "val_" + (_stem.split("val_", 1)[1] if "val_" in _stem else _stem)
            _w = Walidacja(
                _sciezka, dict(sample_rate=ae_sample_rate, max_wav_len=int(ae_sample_rate * max_wav_sec),
                               max_text_len=max_text_len, affricate_ligatures=affricate_ligatures, lang_tags=lang_tags,
                               latents_dir=latents_dir, context_chars=context_chars, history_frames=history_frames, audio_history_only=audio_history_only,
                               text_audio_history=text_audio_history, latent_hop=hop_length * chunk_compress_factor),
                rank, dist.get_world_size() if dist.is_initialized() else 1, device,
                batch_seconds=2 * (batch_seconds or 160.0), max_batch=max_batch, prefiks=_prefiks)
            walidacje.append((_prefiks, _w))
            if rank == 0:
                print(f"[walidacja] {_prefiks}: {_w.n_klipow} klipów ({_w.sekundy / 3600:.2f} h) z {_sciezka}, "
                      f"co {val_every} kroków; {len(_w.partie)} partii na kartę")

    # Sampler Setup
    if "sample_weight" in dataset.df.columns:
        w = dataset.df["sample_weight"].astype(float).fillna(0.0).values
        sampler = DistributedWeightedSampler(
            torch.from_numpy(w).double(), num_replicas=dist.get_world_size() if dist.is_initialized() else 1, rank=rank
        )
    elif dist.is_initialized():
        sampler = DistributedSampler(dataset, shuffle=True)
    else:
        # Calculate inverse-frequency weights for balanced speaker sampling
        speaker_ids = dataset.speaker_ids
        unique_speakers, counts = np.unique(speaker_ids, return_counts=True)
        freq = dict(zip(unique_speakers, counts))
        print(f"Speaker counts: {freq}")
        
        sample_weights = np.array([1.0 / freq[sid] for sid in speaker_ids])
        sample_weights = sample_weights / sample_weights.sum()
        weights = torch.from_numpy(sample_weights).double()
        sampler = WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True)
    
    if batch_seconds and batch_seconds > 0:
        sampler = BucketBatchSampler(dataset.durations(), batch_seconds, max_batch=max_batch,
                                     num_replicas=dist.get_world_size() if dist.is_initialized() else 1, rank=rank,
                                     seed=1234)
        if rank == 0:
            print(f"[kubełki] budżet {batch_seconds:g} s na kartę (x Ke={Ke}), najwyżej {max_batch} klipów; "
                  f"{len(sampler)} partii na epokę na kartę")
        loader_batching = dict(batch_sampler=sampler)
    else:
        loader_batching = dict(batch_size=batch_size, sampler=sampler)
    dataloader = DataLoader(
        dataset, 
        **loader_batching,
        num_workers=num_workers, 
        collate_fn=collate_text2latent,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
        worker_init_fn=functools.partial(seed_worker, rank=rank, start_step=global_step),
    )
    
    @torch.no_grad()
    def prepare_history(batch):
        if len(batch) < 11:
            return None
        tail, lengths = (v.to(device) for v in batch[10])
        if not latents_dir:
            tail = compress_latents(ae_encoder(mel_spec(tail)), factor=chunk_compress_factor)[..., :history_frames]
            stride = hop_length * chunk_compress_factor
            lengths = (lengths + stride - 1) // stride
        tail = ((tail - mean) / std) * normalizer_scale
        valid = torch.arange(history_frames, device=device)[None, :] >= history_frames - lengths[:, None]
        return tail * valid[:, None, :]

    # Validation Batch
    try:
        val_batch = next(iter(dataloader))
        val_history = prepare_history(val_batch)
        val_context = tuple(x[:1].to(device) for x in val_batch[9]) if len(val_batch) >= 10 and val_batch[9] is not None else None
        val_batch = val_batch[:9]
        # Handle unpacking dynamically for validation too
        if len(val_batch) == 9:
            val_wavs, val_text_ids, val_text_masks, val_lengths, _, val_ref_wavs, val_ref_lengths, val_is_self, _ = val_batch
        else:
            val_wavs, val_text_ids, val_text_masks, val_lengths, _, val_ref_wavs, val_ref_lengths, val_is_self = val_batch

        val_wavs = val_wavs[:4].to(device)
        val_text_ids = val_text_ids[:4].to(device)
        val_text_masks = val_text_masks[:4].to(device)
        val_ref_wavs = val_ref_wavs[:4].to(device)
        val_ref_lengths = val_ref_lengths[:4].to(device)
        val_is_self = val_is_self[:4].to(device)
        
        with torch.no_grad():
            if latents_dir:
                val_z_1 = ((val_wavs - mean) / std) * normalizer_scale
            else:
                val_mel = mel_spec(val_wavs.squeeze(1))
                val_z = ae_encoder(val_mel)
                val_z = compress_latents(val_z, factor=chunk_compress_factor)
                val_z_1 = ((val_z - mean) / std) * normalizer_scale
            
            B_val, C, T_val = val_z_1.shape
            
            # Use valid lengths for validation to match training
            if latents_dir:
                valid_z_len_val = val_lengths[:4].to(device).long().clamp(min=1, max=T_val)
            else:
                valid_mel_len_val = val_lengths[:4].to(device).float() / hop_length
                valid_z_len_val = (valid_mel_len_val / chunk_compress_factor).ceil().long().clamp(min=1, max=T_val)

            # Encode Ref
            if latents_dir:
                val_z_ref_full = ((val_ref_wavs - mean) / std) * normalizer_scale
                valid_z_len_ref = val_ref_lengths[:4].to(device).long().clamp(min=1, max=val_z_ref_full.shape[2])
            else:
                val_mel_ref = mel_spec(val_ref_wavs.squeeze(1))
                val_z_ref_full_enc = ae_encoder(val_mel_ref)
                val_z_ref_full_enc = compress_latents(val_z_ref_full_enc, factor=chunk_compress_factor)
                val_z_ref_full = ((val_z_ref_full_enc - mean) / std) * normalizer_scale
                valid_mel_len_ref = val_ref_lengths[:4].to(device).float() / hop_length
                valid_z_len_ref = (valid_mel_len_ref / chunk_compress_factor).ceil().long().clamp(min=1, max=val_z_ref_full.shape[2])
            
            # Use build_reference_only for correct inference behavior
            val_z_ref, val_ref_enc_mask = build_reference_only(
                val_z_ref_full, valid_z_len_ref, device, max_frames=256
            )
            
    except Exception as e:
        if rank == 0:
            print(f"Validation batch init failed: {e}")
        val_batch = None

    if rank == 0:
        print("Starting training loop...")

    epoch = 0
    epoch_base = global_step  # offsets set_epoch so a resume does not replay the epoch-0 draw order
    last_saved_step = global_step  # the checkpoint we resumed from (or step 0) is not written again
    last_latest_step = global_step

    prof = StepProfiler(device, profile) if profile > 0 and rank == 0 else None
    if compile_vf:
        # torch.compile w miejscu (nn.Module.compile): klucze state_dict bez prefiksu _orig_mod, więc punkty
        # kontrolne zostają zgodne. dynamic=True, bo kubełki dają w każdym kroku inny kształt partii.
        import torch._dynamo as _dynamo   # `import torch.x` w funkcji zrobiłby z `torch` zmienną lokalną
        _dynamo.config.cache_size_limit = max(_dynamo.config.cache_size_limit, 64)
        unwrap_ddp(vf_estimator).compile(dynamic=True)
        if rank == 0:
            print("[compile] pole wektorowe: torch.compile(dynamic=True); pierwsze kroki z nowymi kształtami będą wolne")
    kernel_prof = None
    metryki = Metryki(
        rank, log_every, peak_tflops, count_params(unwrap_ddp(vf_estimator)), count_params(unwrap_ddp(text_encoder)),
        count_params(unwrap_ddp(reference_encoder)), wandb_project=wandb_project, wandb_name=wandb_name,
        checkpoint_dir=checkpoint_dir, world_size=dist.get_world_size() if dist.is_initialized() else 1, device=device,
        config={"tts": full_config, "audio_history_only": audio_history_only, "text_audio_history": text_audio_history, "avg_every": avg_every, "batch_seconds": batch_seconds, "Ke": Ke, "lr": lr,
                "world_size": dist.get_world_size() if dist.is_initialized() else 1, "latents_dir": latents_dir,
                "peak_tflops": peak_tflops},
    )
    steps_seen = 0
    last_val_step = global_step

    def _przygotuj_walidacje(b):
        """Partia walidacyjna -> znormalizowane latenty i długości, tak samo jak w kroku treningu."""
        v_wavs, v_ids, v_tmask, v_len = (x.to(device) for x in b[:4])
        v_ref, v_ref_len, v_self = (x.to(device) for x in b[5:8])
        if latents_dir:
            vz = ((v_wavs - mean) / std) * normalizer_scale
            vz_ref = ((v_ref - mean) / std) * normalizer_scale
            vlen = v_len.long().clamp(min=1, max=vz.shape[2])
            vlen_ref = v_ref_len.long().clamp(min=1, max=vz_ref.shape[2])
        else:
            chunk = hop_length * chunk_compress_factor
            enc = lambda w: compress_latents(ae_encoder(mel_spec(F.pad(w, (0, (-w.shape[-1]) % chunk)).squeeze(1))),
                                             factor=chunk_compress_factor)
            vz = ((enc(v_wavs) - mean) / std) * normalizer_scale
            vz_ref = ((enc(v_ref) - mean) / std) * normalizer_scale
            vlen = (v_len.float() / hop_length / chunk_compress_factor).ceil().long().clamp(min=1, max=vz.shape[2])
            vlen_ref = (v_ref_len.float() / hop_length / chunk_compress_factor).ceil().long().clamp(min=1, max=vz_ref.shape[2])
        vT = int(vlen.max())
        vz = vz[:, :, :vT]
        vz = vz * (torch.arange(vT, device=device)[None] < vlen[:, None]).unsqueeze(1).float()
        vz_ref = vz_ref * (torch.arange(vz_ref.shape[2], device=device)[None] < vlen_ref[:, None]).unsqueeze(1).float()
        return vz, vlen, vz_ref, vlen_ref, v_self, v_ids, v_tmask, prepare_history(b)

    _val_amp = (lambda: torch.autocast(device_type=device.type, dtype=amp_dtype)) if amp_dtype else contextlib.nullcontext
    _val_tile = (lambda n: unwrap_ddp(vf_estimator).tile.expand(n, -1, -1)) if u_key is not None else (lambda n: None)

    while global_step < max_steps:
        if hasattr(sampler, 'set_epoch'): sampler.set_epoch(epoch_base + epoch)
        epoch += 1

        text_encoder.train()
        reference_encoder.train(not freeze_reference)
        vf_estimator.train()

        progress_bar = tqdm(dataloader, desc=f"{'[FT] ' if finetune else ''}Step {global_step}")
        epoch_loss = 0.0
        num_batches = 0
        spfm_dirty_total = 0
        spfm_total_samples = 0
        spfm_score_sum = 0.0
        spfm_call_batches = 0
        epoch_rsf_rand = 0.0
        epoch_rsf_aug = 0.0

        for batch_idx, batch in enumerate(timed_batches(progress_bar, prof)):
            if global_step >= max_steps: break

            history = prepare_history(batch)
            context = tuple(x.to(device) for x in batch[9]) if len(batch) >= 10 and batch[9] is not None else None
            batch = batch[:9]
            if len(batch) == 9:
                (
                    wavs, text_ids, text_masks, lengths, speaker_ids,
                    ref_wavs, ref_lengths, is_self_ref, ref_speaker_ids,
                ) = batch
                ref_speaker_ids = ref_speaker_ids.to(device)
            else:
                wavs, text_ids, text_masks, lengths, speaker_ids, ref_wavs, ref_lengths, is_self_ref = batch
                ref_speaker_ids = speaker_ids
            
            wavs = wavs.to(device)
            text_ids = text_ids.to(device)
            text_masks = text_masks.to(device)
            ref_wavs = ref_wavs.to(device)
            ref_lengths = ref_lengths.to(device)
            is_self_ref = is_self_ref.to(device)
            speaker_ids = speaker_ids.to(device)
            if ref_speaker_ids is None:
                ref_speaker_ids = speaker_ids
            
            # Sanity Check Logging (every 100 steps)
            if global_step % 100 == 0:
                same_speaker = (speaker_ids == ref_speaker_ids).float().mean().item()
                self_ref_ratio = is_self_ref.float().mean().item()
                
                if same_speaker < 0.99:
                     print(f"WARNING: Speaker Mismatch! Same-speaker ratio: {same_speaker:.2f}")
                
                if global_step % 1000 == 0:
                     cross_ref_ratio = 1.0 - self_ref_ratio
                     print(f"[Ref Check] Step {global_step} | Self-Ref: {self_ref_ratio:.2f} | Cross-Ref: {cross_ref_ratio:.2f} | Same-Spk: {same_speaker:.2f}")

            B = wavs.shape[0]

            with torch.no_grad():
              if latents_dir:   # gotowe latenty [B, 144, T] z policz_latenty.py; tylko normalizacja
                z_1 = ((wavs - mean) / std) * normalizer_scale
                z_ref_full = ((ref_wavs - mean) / std) * normalizer_scale
              else:
                  # zero-pad to whole hop * chunk_compress_factor chunks, the layout the AE and inference use
                  chunk = hop_length * chunk_compress_factor
                  wavs = F.pad(wavs, (0, (-wavs.shape[-1]) % chunk))
                  ref_wavs = F.pad(ref_wavs, (0, (-ref_wavs.shape[-1]) % chunk))
                  mel = mel_spec(wavs.squeeze(1))
                  z = ae_encoder(mel)
                  z = compress_latents(z, factor=chunk_compress_factor)
                  z_1 = ((z - mean) / std) * normalizer_scale

                  mel_ref = mel_spec(ref_wavs.squeeze(1))
                  z_ref_full_enc = ae_encoder(mel_ref)
                  z_ref_full_enc = compress_latents(z_ref_full_enc, factor=chunk_compress_factor)
                  z_ref_full = ((z_ref_full_enc - mean) / std) * normalizer_scale
            if prof: prof.mark("kopia na GPU + latenty (enkoder kodeka)")

            _, C, T = z_1.shape
            if latents_dir:   # długości są już w klatkach
                valid_z_len = lengths.to(device).long().clamp(min=1, max=T)
            else:
                valid_mel_len = lengths.to(device).float() / hop_length
                valid_z_len = (valid_mel_len / chunk_compress_factor).ceil().long().clamp(min=1, max=T)
            # drop the centred STFT's extra frame: inference has no masked frame after the longest row
            T = int(valid_z_len.max())
            z_1 = z_1[:, :, :T]

            latent_mask = (torch.arange(T, device=device).expand(B, T) < valid_z_len.unsqueeze(1)).unsqueeze(1).float()
            z_1 = z_1 * latent_mask

            if latents_dir:
                valid_z_len_ref = ref_lengths.to(device).long().clamp(min=1, max=z_ref_full.shape[2])
            else:
                valid_mel_len_ref = ref_lengths.to(device).float() / hop_length
                valid_z_len_ref = (valid_mel_len_ref / chunk_compress_factor).ceil().long().clamp(min=1, max=z_ref_full.shape[2])

            T_ref_in = z_ref_full.shape[2]
            ref_full_mask = (torch.arange(T_ref_in, device=device).expand(B, T_ref_in) < valid_z_len_ref.unsqueeze(1)).unsqueeze(1).float()
            z_ref_full = z_ref_full * ref_full_mask

            z_ref, ref_enc_mask, train_T_lat, target_loss_mask = build_reference_from_latents(
                z_1, valid_z_len, z_ref_full, valid_z_len_ref, is_self_ref, device,
                chunk_compress_factor=chunk_compress_factor
            )
            if prof: prof.mark("wycinki wzorca głosu")

            amp_ctx = (lambda: torch.autocast(device_type=device.type, dtype=amp_dtype)) if amp_dtype else contextlib.nullcontext
            # raz, w 3. kroku przebiegu: dokładne FLOPs licznikiem PyTorcha do kalibracji szacunku MFU
            steps_seen += 1
            # --profile_kernels N: profiler PyTorcha na prawdziwych krokach treningu (karta 0), od 30. kroku
            if rank == 0 and profile_kernels > 0 and steps_seen == 30:
                from torch.profiler import ProfilerActivity, profile as _tprofile
                kernel_prof = _tprofile(activities=[ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else []))
                kernel_prof.__enter__()
            if kernel_prof is not None and steps_seen == 30 + profile_kernels:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                kernel_prof.__exit__(None, None, None)
                for _klucz in ("self_cuda_time_total", "self_device_time_total"):
                    try:
                        print(f"[kernele] {profile_kernels} kroków treningu, według czasu na GPU:")
                        print(kernel_prof.key_averages().table(sort_by=_klucz, row_limit=30, max_name_column_width=80))
                        print("[kernele] według operacji PyTorcha (z wywołaniami potomnymi):")
                        print(kernel_prof.key_averages().table(sort_by=_klucz.replace("self_", ""), row_limit=30, max_name_column_width=80))
                        break
                    except Exception:
                        continue
                kernel_prof = None
            flop_counter = None
            if rank == 0 and metryki.kalibracja is None and steps_seen == 3:
                from torch.utils.flop_counter import FlopCounterMode
                flop_counter = FlopCounterMode(display=False)
                flop_counter.__enter__()
            with amp_ctx():
                ref_values = reference_encoder(z_ref, mask=ref_enc_mask)

            if global_step % 1000 == 0:
                with torch.no_grad():
                    z_ref_noise = z_ref.clone()
                    inv_mask = 1.0 - ref_enc_mask
                    z_ref_noise = z_ref_noise + inv_mask * torch.randn_like(z_ref) * 10.0
                    ref_vals_noise = reference_encoder(z_ref_noise, mask=ref_enc_mask)
                    diff = (ref_vals_noise - ref_values).abs().max().item()
                    if diff > 1e-5:
                        print(
                            f"WARNING: ReferenceEncoder is sensitive to padded values! Max Diff: {diff}"
                        )

            with amp_ctx():
                h_text = text_encoder(text_ids, ref_values, text_mask=text_masks, context=context, history=history)
            
            # (latent_mask already computed above; z_1 masked)
            T_txt = h_text.shape[2]

            with amp_ctx():
              spfm_out = spfm_forward_mask(
                  global_step=global_step,
                  max_steps=max_steps,
                  spfm_start_override=spfm_start_override,
                  z_1=z_1,
                  h_text=h_text,
                  ref_values=ref_values,
                  latent_mask=latent_mask,
                  target_loss_mask=target_loss_mask,
                  text_masks=text_masks,
                  valid_z_len=valid_z_len,
                  vf_estimator=vf_estimator,
                  u_text=u_text,
                  u_ref=u_ref,
                  sigma_min=sigma_min,
                  device=device,
                  B=B,
                  rank=rank,
                  u_key=u_key,
              )
            spfm_mask = spfm_out.spfm_mask
            if prof: prof.mark("enkodery wzorca i tekstu (+ SPFM)")
            if spfm_out.ran_spfm:
                spfm_dirty_total += spfm_out.dirty_count
                spfm_total_samples += B
                spfm_score_sum += spfm_out.spfm_score_mean()
                spfm_call_batches += 1

            z_1_exp = z_1.repeat_interleave(Ke, dim=0)
            h_text_exp = h_text.repeat_interleave(Ke, dim=0)
            ref_values_exp = ref_values.repeat_interleave(Ke, dim=0)
            text_masks_base_exp = text_masks.repeat_interleave(Ke, dim=0)
            latent_mask_exp = latent_mask.repeat_interleave(Ke, dim=0)
            target_loss_mask_exp = target_loss_mask.repeat_interleave(Ke, dim=0)
            spfm_mask_exp = spfm_mask.repeat_interleave(Ke, dim=0)

            B_eff = B * Ke
            t = torch.rand(B_eff, device=device)
            with torch.no_grad():
                x_0 = torch.randn(B_eff, C, T, device=device)
                t_broad = t.view(B_eff, 1, 1)
                x_t = (1 - (1 - sigma_min) * t_broad) * x_0 + t_broad * z_1_exp
                v_target = z_1_exp - (1 - sigma_min) * x_0

            # CFG & SPFM routing: prob_both drops both; (prob_both, puncond) drops text only
            cfg_rand = torch.rand(B_eff, device=device)
            drop_both = cfg_rand < prob_both_uncond
            drop_text_only = (cfg_rand >= prob_both_uncond) & (cfg_rand < puncond)
            force_text_uncond = drop_both | drop_text_only
            force_style_uncond = drop_both
            is_dirty = (spfm_mask_exp.view(B_eff) < 0.5)
            force_text_uncond = force_text_uncond | is_dirty
            force_style_uncond = force_style_uncond | is_dirty

            mask_text_uncond = force_text_uncond.view(-1, 1, 1).float()
            mask_text_cond = 1.0 - mask_text_uncond
            mask_style_uncond = force_style_uncond.view(-1, 1, 1).float()
            mask_style_cond = 1.0 - mask_style_uncond

            u_text_padded = F.pad(u_text, (0, T_txt - 1))
            u_text_batch = u_text_padded.expand(B_eff, -1, -1)
            h_context = h_text_exp * mask_text_cond + u_text_batch * mask_text_uncond

            mask_uncond_valid = torch.zeros_like(text_masks_base_exp)
            mask_uncond_valid[:, :, 0] = 1.0
            text_mask_final = text_masks_base_exp * mask_text_cond + mask_uncond_valid * mask_text_uncond

            u_ref_batch = u_ref.expand(B_eff, -1, -1)
            ref_values_final = ref_values_exp * mask_style_cond + u_ref_batch * mask_style_uncond

            # style-dropped rows (both-drop, SPFM-dirty) key on u_key
            style_keys_final = None
            if u_key is not None:
                tile = unwrap_ddp(vf_estimator).tile.expand(B_eff, -1, -1)
                style_keys_final = torch.where(mask_style_uncond > 0.5, u_key.expand(B_eff, -1, -1), tile)

            x_t_in = x_t * latent_mask_exp
            with amp_ctx():
                v_pred = vf_estimator(
                    noisy_latent=x_t_in,
                    text_emb=h_context,
                    style_ttl=ref_values_final,
                    latent_mask=latent_mask_exp,
                    text_mask=text_mask_final,
                    current_step=t,
                    style_keys=style_keys_final,
                )
            v_pred = v_pred.float()   # strata i porównania w float32
            if prof: prof.mark("przygotowanie CFG + pole wektorowe w przód")

            final_mask = latent_mask_exp * target_loss_mask_exp
            mask_ct = final_mask.expand(-1, C, -1)
            # zapamiętane przed krokiem optymalizatora: po nim global_step jest już o 1 większy
            rsf_w_kroku = rsf_enabled and global_step >= rsf_start_step
            if rsf_w_kroku:
                if rsf_z_sil is None:
                    rsf_z_sil = silence_latent(ae_encoder, mel_spec, mean, std, normalizer_scale,
                                               chunk_compress_factor, ae_sample_rate, device)
                    if rank == 0:
                        print(f"[RSF] on from step {global_step}: lambda_rand {rsf_cfg['lambda_rand']} "
                              f"lambda_aug {rsf_cfg['lambda_aug']}; silence latent norm {rsf_z_sil.norm().item():.3f}")
                v_rand, v_aug, m_rand = rsf_negative_targets(
                    z_1_exp, latent_mask_exp, x_0, valid_z_len.repeat_interleave(Ke), rsf_z_sil, Ke, sigma_min,
                    fps=ae_sample_rate / hop_length / chunk_compress_factor,
                )
                loss, rsf_rand, rsf_aug = rsf_loss(v_pred, v_target, mask_ct, v_rand, v_aug, m_rand,
                                                   rsf_cfg["lambda_rand"], rsf_cfg["lambda_aug"])
                epoch_rsf_rand += rsf_rand
                epoch_rsf_aug += rsf_aug
            else:
                loss_raw = F.l1_loss(v_pred, v_target, reduction='none')
                loss = (loss_raw * mask_ct).sum() / (mask_ct.sum() + 1e-8)

            if global_step % 1000 == 0 and rank == 0:
                with torch.no_grad():
                    dirty_rate = (spfm_mask_exp < 0.5).float().mean().item()
                    p_text_uncond_eff = force_text_uncond.float().mean().item()
                    p_style_uncond_eff = force_style_uncond.float().mean().item()
                    print(
                        f"\nStep {global_step} (pre-step) training debug: "
                        f"z1 std={z_1_exp.std().item():.3f} | x0 std={x_0.std().item():.3f} | "
                        f"v_target std={v_target.std().item():.3f} | v_pred std={v_pred.std().item():.3f}\n"
                        f"  final_mask_mean={final_mask.mean().item():.3f} | spfm dirty_rate={dirty_rate:.3f} | "
                        f"eff_text_uncond={p_text_uncond_eff:.3f} | eff_style_uncond={p_style_uncond_eff:.3f}"
                    )

            loss = loss / accumulation_steps
            loss.backward()
            if flop_counter is not None:
                flop_counter.__exit__(None, None, None)
                metryki.kalibruj(flop_counter.get_total_flops(),
                                 metryki.flops_wzor(B, Ke, T, text_ids.shape[1], z_ref.shape[2], spfm_out.ran_spfm))
            if prof: prof.mark("strata + przejście wstecz")

            if (batch_idx + 1) % accumulation_steps == 0:
                if not avg_mode:
                    all_reduce_grads(uncond_tokens)
                torch.nn.utils.clip_grad_norm_(params, 10.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if avg_mode and global_step % avg_every == 0:
                    average_weights(avg_modules)
                    if ema is not None:
                        ema.update()
                elif ema is not None and not avg_mode:
                    ema.update()

            loss_val = loss.item() * accumulation_steps
            epoch_loss += loss_val
            _klatki = float(valid_z_len.sum().item())
            _extra = {}
            if spfm_out.ran_spfm:
                _extra["spfm/dirty_rate_partii"] = spfm_out.dirty_count / max(B, 1)
            if rsf_w_kroku:
                _extra["train/rsf_rand"] = float(rsf_rand); _extra["train/rsf_aug"] = float(rsf_aug)
            metryki.krok(global_step, loss_val, scheduler.get_last_lr()[0], B, Ke, T, text_ids.shape[1], z_ref.shape[2],
                         _klatki, _klatki * hop_length * chunk_compress_factor / ae_sample_rate, spfm_out.ran_spfm, _extra)
            if prof:
                prof.mark("optymalizator + uśrednianie wag + .item()")
                prof.step_done()
            num_batches += 1
            postfix = dict(
                loss=epoch_loss / num_batches,
                step=global_step,
                lr=scheduler.get_last_lr()[0],
            )
            if finetune:
                postfix["mode"] = "FT"
            if rsf_enabled and global_step >= rsf_start_step:
                postfix["rsf_rand"] = epoch_rsf_rand / num_batches
                postfix["rsf_aug"] = epoch_rsf_aug / num_batches
            progress_bar.set_postfix(**postfix)

            # strata walidacyjna (wszystkie karty naraz; wagi właśnie uśrednione, bo val_every % avg_every == 0)
            if walidacje and global_step % val_every == 0 and global_step != last_val_step:
                last_val_step = global_step
                for _prefiks, walidacja in walidacje:
                    _t0 = time.time()
                    _w = walidacja((unwrap_ddp(text_encoder), unwrap_ddp(reference_encoder), unwrap_ddp(vf_estimator)),
                                   _przygotuj_walidacje, _val_amp, sigma_min, _val_tile)
                    if rank == 0:
                        _k = f"{_prefiks}/loss"
                        print(f"\n[walidacja] krok {global_step}: {_k} {_w[_k]:.4f} | "
                              + " ".join(f"{k.split('/')[-1]} {v:.5f}" for k, v in _w.items() if k != _k)
                              + f" | {time.time() - _t0:.0f} s")
                        metryki.loguj(_w, global_step)
                        _plik = os.path.join(checkpoint_dir, "walidacja.csv" if _prefiks == "val" else f"walidacja_{_prefiks[4:]}.csv")
                        _nowy = not os.path.exists(_plik)
                        with open(_plik, "a", encoding="utf-8") as _f:
                            if _nowy:
                                _f.write("krok," + ",".join(_w) + "\n")
                            _f.write(f"{global_step}," + ",".join(f"{v:.6f}" for v in _w.values()) + "\n")

            # under accumulation global_step stays on a multiple of 1000 for several micro-batches: save once
            # ckpt_latest.pt: ten sam stan co zwykły punkt kontrolny, nadpisywany co latest_every kroków (bez próbek
            # i bez kopii EMA). Zapis przez plik tymczasowy, więc przerwanie w trakcie nie psuje poprzedniej wersji.
            if (latest_every > 0 and global_step % latest_every == 0 and global_step % save_every != 0
                    and global_step != last_latest_step and rank == 0):
                last_latest_step = global_step
                _ckpt = {
                    "vf_estimator": ddp_state_dict(vf_estimator),
                    "text_encoder": ddp_state_dict(text_encoder),
                    "reference_encoder": ddp_state_dict(reference_encoder),
                    "u_text": u_text.data,
                    "u_ref": u_ref.data,
                    **({"u_key": u_key.data} if u_key is not None else {}),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "global_step": global_step,
                    **({"text_audio_history": True} if text_audio_history else {}),
                    **({"audio_history_only": True} if audio_history_only else {}),
                    **({"freeze_reference": freeze_reference} if context_chars else {}),
                }
                if ema is not None:
                    _ckpt["ema"] = ema.state_dicts()
                _path = os.path.join(checkpoint_dir, "ckpt_latest.pt")
                torch.save(_ckpt, _path + ".tmp")
                os.replace(_path + ".tmp", _path)
                with open(os.path.join(checkpoint_dir, "ckpt_latest.step.tmp"), "w") as _f:
                    _f.write(str(global_step))
                os.replace(os.path.join(checkpoint_dir, "ckpt_latest.step.tmp"), os.path.join(checkpoint_dir, "ckpt_latest.step"))
                del _ckpt
                print(f"Saved ckpt_latest.pt (step {global_step})")

            if global_step % save_every == 0 and global_step != last_saved_step and rank == 0:
                last_saved_step = global_step
                ckpt_path = os.path.join(checkpoint_dir, f"ckpt_step_{global_step}.pt")
                ckpt = {
                    "vf_estimator": ddp_state_dict(vf_estimator),
                    "text_encoder": ddp_state_dict(text_encoder),
                    "reference_encoder": ddp_state_dict(reference_encoder),
                    "u_text": u_text.data,
                    "u_ref": u_ref.data,
                    **({"u_key": u_key.data} if u_key is not None else {}),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "global_step": global_step,
                    **({"text_audio_history": True} if text_audio_history else {}),
                    **({"audio_history_only": True} if audio_history_only else {}),
                    **({"freeze_reference": freeze_reference} if context_chars else {}),
                }
                if ema is not None:
                    ckpt["ema"] = ema.state_dicts()
                torch.save(ckpt, ckpt_path)
                print(f"Saved checkpoint to {ckpt_path}")
                if ema is not None:
                    # The EMA weights as an ordinary checkpoint, loadable by inference / export as is.
                    ema_ckpt = ema_checkpoint(ckpt)
                    ema_path = os.path.join(checkpoint_dir, "ema", f"ckpt_step_{global_step}.pt")
                    os.makedirs(os.path.dirname(ema_path), exist_ok=True)
                    torch.save(ema_ckpt, ema_path)
                    print(f"Saved EMA checkpoint to {ema_path}")
                del ckpt
                if milestone_every > 0 and global_step % milestone_every == 0:
                    # twarde dowiązanie (bez kopiowania); po skasowaniu przez keep_checkpoints plik zostaje w kamienie/
                    for _src, _dst_dir in ((ckpt_path, os.path.join(checkpoint_dir, "kamienie")),
                                           (os.path.join(checkpoint_dir, "ema", f"ckpt_step_{global_step}.pt"),
                                            os.path.join(checkpoint_dir, "kamienie", "ema"))):
                        if not os.path.exists(_src):
                            continue
                        os.makedirs(_dst_dir, exist_ok=True)
                        _dst = os.path.join(_dst_dir, os.path.basename(_src))
                        if not os.path.exists(_dst):
                            try:
                                os.link(_src, _dst)
                            except OSError:
                                shutil.copy2(_src, _dst)
                    print(f"Kamień milowy: {checkpoint_dir}/kamienie/ckpt_step_{global_step}.pt")
                if keep_checkpoints > 0:
                    for _dir in (checkpoint_dir, os.path.join(checkpoint_dir, "ema")):
                        _old = sorted(glob.glob(os.path.join(_dir, "ckpt_step_*.pt")), key=lambda x: int(x.split("_")[-1].split(".")[0]))
                        for _path in _old[:-keep_checkpoints]:
                            os.remove(_path)
                print("Running inference (periodic log)...")

                # Unwrap for inference to avoid DDP sync issues on single rank
                vf_infer = unwrap_ddp(vf_estimator)
                te_infer = unwrap_ddp(text_encoder)
                re_infer = unwrap_ddp(reference_encoder)

                vf_infer.eval()
                te_infer.eval()
                re_infer.eval()
                dev = str(device) if isinstance(device, torch.device) else device

                prompt_files = []
                vc_files = []
                try:
                    if eval_phrases:   # zdania próbne z konfiguracji: surowy tekst, bez espeak
                        eval_phrase_rows = [("pl", "proba", [normalize_text(s) for s in eval_phrases])]
                    else:
                        eval_phrase_rows = build_periodic_eval_phrases(affricate_ligatures)

                    # One reference for all prompts. Fall back to the validation clip when no WAV was supplied.
                    ref_z, ref_mask = None, None
                    if ref_wav_torch_v1 is not None:
                        with torch.no_grad():
                            encoded = compress_latents(ae_encoder(mel_spec(ref_wav_torch_v1)), factor=chunk_compress_factor)
                            ref_z_norm = ((encoded - mean) / std) * normalizer_scale
                            ref_z, ref_mask = build_reference_only(
                                ref_z_norm, torch.tensor([ref_z_norm.shape[2]], device=device), device, max_frames=256)
                        suffix = "voice1"
                    elif val_batch is not None and val_z_ref is not None:
                        ref_z, ref_mask = val_z_ref[:1], val_ref_enc_mask[:1]
                        suffix = "val_sample"

                    if ref_z is not None:
                        with torch.no_grad():
                            style_ttl = re_infer(ref_z, mask=ref_mask)
                            style_dp = (dp_model.ref_encoder(ref_z, mask=ref_mask).reshape(1, 8, 16)
                                        if dp_model is not None else None)
                        generuj = functools.partial(sample_audio,
                            vf_infer, te_infer, re_infer, ae_decoder,
                            z_ref=None, ref_enc_mask=None,
                            mean=mean, std=std,
                            duration_predictor=dp_model,
                            steps=16,
                            device=dev,
                            latent_dim=latent_dim,
                            chunk_compress_factor=chunk_compress_factor,
                            normalizer_scale=normalizer_scale,
                            style_ttl=style_ttl,
                            style_dp=style_dp,
                            uncond_params=uncond_params,
                            cfg_scale=4.0,
                        )
                        for lang, label, sentences in eval_phrase_rows:
                            for i, text in enumerate(sentences):
                                ids = text_to_indices_multilang(text, base_lang=lang)
                                if lang_tags:
                                    ids = wrap_lang_tags(ids, lang)
                                txt_ids = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
                                txt_mask = torch.ones(1, 1, txt_ids.shape[1], device=device)

                                wav_out = generuj(txt_ids, txt_mask, debug_label=f"{label}_{suffix}")
                                wav = wav_out.squeeze().cpu().numpy()
                                path = os.path.join(log_dir, f"step_{global_step}_{label}_{i+1}_{suffix}.wav")
                                sf.write(path, wav, ae_sample_rate)
                                prompt_files.append(path)

                        if history_frames:
                            akapit = ("Gdy wyszliśmy z domu, ulica była jeszcze cicha.",
                                      "Dopiero za rogiem usłyszeliśmy kroki. Kto mógł tam być?",
                                      "Przystanęliśmy na chwilę i wtedy zza bramy wybiegł nasz pies.")
                            tokens = [text_to_indices_multilang(normalize_text(t), base_lang="pl") for t in akapit]
                            variants = [("kontynuacja", False)]
                            if text_audio_history:
                                variants.append(("kontynuacja_tekst_audio", True))
                            for label, with_text in variants:
                                kawalki, historia = [], None
                                with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                                    torch.default_generator.manual_seed(400000)
                                    if device.type == "cuda":
                                        torch.cuda.manual_seed(400000)
                                    for i, ids in enumerate(tokens):
                                        target = torch.tensor(wrap_lang_tags(ids, "pl") if lang_tags else ids, device=device)
                                        ctx = None
                                        if with_text and i:
                                            left = target.new_tensor(tokens[i - 1][-context_chars:])
                                            ctx = pack_context([(left, target, target[:0])])
                                        wav, historia = generuj(target[None], torch.ones(1, 1, len(target), device=device),
                                                               cfg_scale=1.0, context=ctx, history=historia, return_history=True)
                                        kawalki.append(wav.reshape(-1).cpu())
                                path = os.path.join(log_dir, f"step_{global_step}_{label}.wav")
                                sf.write(path, torch.cat(kawalki).numpy(), ae_sample_rate)
                                prompt_files.append(path)

                    # VC Check: val_batch[0] content → reference.wav speaker
                    # Saves source audio + converted output so content preservation can be verified.
                    vc_ref_path = "reference.wav"
                    if val_batch is not None and os.path.exists(vc_ref_path):
                        try:
                            # Save source for comparison
                            source_path = os.path.join(log_dir, f"step_{global_step}_vc_source.wav")
                            sf.write(
                                source_path,
                                val_wavs[0].squeeze().cpu().numpy() if val_wavs is not None else None,
                                ae_sample_rate,
                            )

                            # Load reference.wav
                            vc_ref_np, vc_ref_sr = sf.read(vc_ref_path, dtype="float32", always_2d=True)
                            vc_ref_wav = codec_pcm16_mono(torch.from_numpy(vc_ref_np), vc_ref_sr,
                                                         ae_sample_rate).to(device)[None]

                            # Build reference latent
                            with torch.no_grad():
                                vc_ref_mel = mel_spec(vc_ref_wav)
                                vc_ref_z = ae_encoder(vc_ref_mel)
                                vc_ref_z = compress_latents(vc_ref_z, factor=chunk_compress_factor)
                                vc_ref_z_norm = ((vc_ref_z - mean) / std) * normalizer_scale
                                vc_ref_z_built, vc_ref_mask = build_reference_only(
                                    vc_ref_z_norm,
                                    torch.tensor([vc_ref_z_norm.shape[2]], device=device),
                                    device,
                                    max_frames=256
                                )

                            # Pre-extract target speaker style values
                            with torch.no_grad():
                                vc_style_ttl = re_infer(vc_ref_z_built, mask=vc_ref_mask)
                                vc_style_dp = None
                                if dp_model is not None:
                                    vc_style_dp = dp_model.ref_encoder(vc_ref_z_built, mask=vc_ref_mask)
                                    vc_style_dp = vc_style_dp.reshape(1, 8, 16)

                            wav_vc = sample_audio(
                                vf_infer, te_infer, re_infer, ae_decoder,
                                val_text_ids[0:1] if val_text_ids is not None else None, 
                                val_text_masks[0:1] if val_text_masks is not None else None,
                                z_ref=None, ref_enc_mask=None,
                                mean=mean, std=std,
                                duration_predictor=dp_model,
                                steps=16,
                                device=dev, debug_label="vc", context=val_context,
                                history=val_history[:1] if val_history is not None else None,
                                latent_dim=latent_dim,
                                chunk_compress_factor=chunk_compress_factor,
                                normalizer_scale=normalizer_scale,
                                style_ttl=vc_style_ttl,
                                style_dp=vc_style_dp,
                                uncond_params=uncond_params,
                                cfg_scale=4.0,
                            )
                            output_path = os.path.join(log_dir, f"step_{global_step}_vc_output.wav")
                            sf.write(
                                output_path,
                                wav_vc.squeeze().cpu().numpy(),
                                ae_sample_rate,
                            )
                            vc_files.extend((source_path, output_path))
                        except Exception as _vc_e:
                            print(f"[Inference] VC check failed: {_vc_e}")

                except Exception as e:
                    print(f"Inference failed: {e}")
                    import traceback
                    traceback.print_exc()
                
                vf_estimator.train()
                text_encoder.train()
                reference_encoder.train(not freeze_reference)
                metryki.audio(prompt_files + vc_files, global_step, ae_sample_rate)

        # Flush remaining gradients if dataloader length is not divisible by accumulation_steps
        if num_batches % accumulation_steps != 0:
            # rescale to the mean over the k micro-batches actually accumulated
            k = num_batches % accumulation_steps
            for p in params:
                if p.grad is not None:
                    p.grad.mul_(accumulation_steps / k)
            if not avg_mode:
                all_reduce_grads(uncond_tokens)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            if avg_mode and global_step % avg_every == 0:
                average_weights(avg_modules)
                if ema is not None:
                    ema.update()
            elif ema is not None and not avg_mode:
                ema.update()

        if spfm_call_batches > 0:
            if dist.is_initialized():
                # Aggregate SPFM stats across all GPUs
                spfm_stats = torch.tensor([
                    spfm_dirty_total, 
                    spfm_total_samples, 
                    spfm_score_sum, 
                    spfm_call_batches
                ], dtype=torch.float64, device=device)
                dist.all_reduce(spfm_stats, op=dist.ReduceOp.SUM)
                spfm_dirty_total = spfm_stats[0].item()
                spfm_total_samples = spfm_stats[1].item()
                spfm_score_sum = spfm_stats[2].item()
                spfm_call_batches = spfm_stats[3].item()

        if spfm_call_batches > 0 and rank == 0:
            epoch_dirty_rate = spfm_dirty_total / max(spfm_total_samples, 1)
            epoch_score_mean = spfm_score_sum / spfm_call_batches
            metryki.loguj({"spfm/dirty_rate_epoki": epoch_dirty_rate, "spfm/score_mean": epoch_score_mean}, global_step)
            print(
                f"[SPFM Epoch] step={global_step} "
                f"dirty_rate={epoch_dirty_rate:.3f} "
                f"score_mean={epoch_score_mean:.3f} "
                f"batches={spfm_call_batches}"
            )

    metryki.koniec()
    if rank == 0:
        print("Training complete.")

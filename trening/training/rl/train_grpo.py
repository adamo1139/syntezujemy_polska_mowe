"""FlowTTS-GRPO post-training of the T2L vector field (arXiv 2606.23190).

Per iteration: `prompts_per_iter` (text, reference clip) prompts, each rolled out as `prompt_repeat` groups, 30% of
them hard cases (Sec 2.5, Table 1); G latents per group from the sampler with an SDE window (flow_grpo.py; without CFG
unless --rollout_cfg); decode, score (rewards.py), advantages, then `updates_per_iter` clipped-ratio updates with a KL
to the frozen starting VF.

Only the vector field trains, so voices exported from the base checkpoint stay valid. With the projected style key
the VF's `tile` is also the text encoder's key, so it is saved on both sides.
"""

import copy
import json
from functools import lru_cache
import os
import queue
import random
import re
import secrets
import time
from pathlib import Path
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.distributed as dist

from training.data.text_vocab import text_to_indices, wrap_lang_tags
from training.rl import flow_grpo as fg
from training.t2l.models.text_encoder import pack_context
from training.t2l.builders import build_models
from training.t2l.data_module import Text2LatentDataset
from training.t2l.sampling import build_reference_only, get_latent_mask
from training.utils import compress_latents, decompress_latents

_PUNCT = r"[.,!?;:\"]"


def _split_punct(w):
    m = re.match(r"^(.*?)(" + _PUNCT + r"*)$", w)
    return m.group(1), m.group(2)


def hard_variant(ipa, text, kind, rng):
    """Sec 2.5 / Table 1 hard case of one prompt, at the same word positions in the IPA and (when given) its text:
    lwr one word x3-5; smr 2-3 words x2-3 (punctuation on the last copy); gsr the sentence twice after a comma.
    lwr / smr fall back to gsr when the positions cannot be matched (the IPA and the text differ in word count, or
    the text has digits, hyphens, dashes or symbols) or no word has 2+ letters. Returns (kind, ipa, text)."""
    iw = ipa.split()
    tw = text.split() if text else None
    if kind in ("lwr", "smr") and text and (len(tw) != len(iw) or re.search(r"[0-9\-\u2013\u2014/&%$]", text)):
        kind = "gsr"
    elig = [j for j, w in enumerate(iw) if len(_split_punct(w)[0]) >= 2]
    if not elig:
        kind = "gsr"
    if kind == "gsr":
        def twice(x):
            x = x.strip()
            return f"{re.sub(_PUNCT + '+$', '', x)}, {x}" + ("" if re.search(_PUNCT + "$", x) else ".")
        return kind, twice(ipa), twice(text) if text else text
    if kind == "lwr":
        picks = {rng.choice(elig): rng.randint(3, 5)}
    else:
        picks = {j: rng.randint(2, 3) for j in rng.sample(elig, min(len(elig), rng.choice([2, 3])))}

    def apply(ws):
        ws = list(ws)
        for j in sorted(picks, reverse=True):
            w, p = _split_punct(ws[j])
            ws[j:j + 1] = [w] * (picks[j] - 1) + [w + p]
        return " ".join(ws)
    return kind, apply(iw), apply(tw) if text else text


def _load_ae(ae_encoder, ae_decoder, path):
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        ck = load_file(path, device="cpu")
    else:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    if "ae_config" in ck:
        from bluecodec.autoencoder.latent_decoder import LatentDecoder1D
        ae_decoder = LatentDecoder1D(cfg=dict(ck["ae_config"]["decoder"])).to(next(ae_encoder.parameters()).device)
    for mod, name in ((ae_encoder, "encoder"), (ae_decoder, "decoder")):
        sd = ck[name] if name in ck else {k[len(name) + 1:]: v for k, v in ck.items() if k.startswith(name + ".")}
        mod.load_state_dict(sd, strict=True)
    return ae_decoder


def sync_gradients(params):
    """Average across ranks, preserving grad=None for parameters unused everywhere."""
    present = torch.tensor([p.grad is not None for p in params], device=params[0].device, dtype=torch.int32)
    dist.all_reduce(present, op=dist.ReduceOp.MAX)
    active = [p for p, flag in zip(params, present.tolist()) if flag]
    if not active:
        return False
    flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in active])
    dist.all_reduce(flat)
    flat.div_(dist.get_world_size())
    for p, segment in zip(active, flat.split([p.numel() for p in active])):
        p.grad = segment.view_as(p)
    return True


def log_iteration(run, record):
    iteration = record["it"]
    if iteration >= run.step:
        metrics = {k: v for k, v in record.items() if isinstance(v, (int, float))}
        run.log(metrics, step=iteration, commit=True)


def start_wandb(cfg, start):
    import wandb

    folder = Path(cfg.out)
    id_file = folder / "wandb_id.txt"
    if not id_file.exists():
        id_file.write_text(secrets.token_hex(8), encoding="utf-8")
    run = wandb.init(project=cfg.wandb, name=cfg.wandb_name, id=id_file.read_text().strip(),
                     resume="allow", dir=str(folder.resolve()), config=vars(cfg))
    if cfg.resume:
        # Logs can extend beyond the last saved optimizer state after an interruption.
        history = {}
        for path in dict.fromkeys([Path(cfg.resume).parent / "grpo_log.jsonl", folder / "grpo_log.jsonl"]):
            if path.exists():
                with path.open(encoding="utf-8") as src:
                    for line in src:
                        if not line.endswith("\n"):  # partially written last record
                            continue
                        rec = json.loads(line)
                        if run.step <= rec["it"] < start:
                            history[rec["it"]] = rec
        for iteration in sorted(history):
            log_iteration(run, history[iteration])
    return run


def init_wandb_for_ranks(cfg, start, rank, world, device):
    if not getattr(cfg, "wandb", None):
        return None
    if world == 1:
        return start_wandb(cfg, start)

    run = None
    error = [None]
    cause = None
    if rank == 0:
        try:
            run = start_wandb(cfg, start)
        except Exception as exc:
            cause = exc
            error[0] = f"W&B initialization failed on rank 0: {type(exc).__name__}: {exc}"
    dist.broadcast_object_list(error, src=0, device=device)
    if error[0]:
        raise RuntimeError(error[0]) from cause
    return run


def train_grpo(cfg, asr=None):
    """cfg: the CLI namespace (cli.py). asr: optional (wav, sr, target_text, lang) -> error rate in [0, 1];
    default Parakeet Ultra WER against the CSV's `asr_text_col` (one Parakeet runtime per scoring worker)."""
    from training.rl.rewards import DNSMOS, DistillMOS, ParakeetASR, ProxyMOS, SheetMOS, SpeakerSim, UTMOS22, clipped_noise_burst

    dev = torch.device(cfg.device)
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if world > 1 else 0
    ranks_per_prompt = getattr(cfg, "ranks_per_prompt", 1)
    if ranks_per_prompt < 1 or world % ranks_per_prompt or cfg.G < 1 or cfg.G % ranks_per_prompt:
        raise ValueError("--ranks_per_prompt must divide both world size and --G")
    local_g = cfg.G // ranks_per_prompt
    os.makedirs(cfg.out, exist_ok=True)
    torch.manual_seed(cfg.seed)
    full = json.load(open(cfg.config, encoding="utf-8"))
    ttl = full["ttl"]
    sr, ccf, ld, ns = full["ae"].get("sample_rate", 44100), ttl["chunk_compress_factor"], ttl["latent_dim"], ttl["normalizer"]["scale"]

    # ---- models: everything frozen but the VF
    te, ref_enc, vf, _, dp, ae_encoder, ae_decoder, mel_spec, hop = build_models(ttl, full["ae"], sr, dev, dp_ckpt_path=cfg.dp_ckpt, dp_cfg=full.get("dp", {}))
    if dp is None:
        raise FileNotFoundError(f"duration predictor not loaded from {cfg.dp_ckpt}")
    ae_decoder = _load_ae(ae_encoder, ae_decoder, cfg.ae_checkpoint)
    base = torch.load(cfg.ckpt, map_location="cpu", weights_only=False, mmap=zipfile.is_zipfile(cfg.ckpt))
    for mod, key in ((te, "text_encoder"), (ref_enc, "reference_encoder"), (vf, "vf_estimator")):
        mod.load_state_dict(base[key], strict=True)
    uncond = None
    if cfg.rollout_cfg != 1.0:                                 # the unconditional tokens the T2L sampler uses
        if base.get("u_text") is None or base.get("u_ref") is None:
            raise ValueError(f"{cfg.ckpt} has no u_text / u_ref: --rollout_cfg {cfg.rollout_cfg} needs them")
        uncond = tuple(base[k].to(dev) if base.get(k) is not None else None for k in ("u_text", "u_ref", "u_key"))
    if cfg.score_workers < 1:
        raise ValueError("--score_workers must be >= 1")
    stats = torch.load(cfg.stats_path, map_location=dev)
    mean, std = stats["mean"].to(dev).view(1, -1, 1), stats["std"].to(dev).view(1, -1, 1)
    for m in (te, ref_enc, vf, dp, ae_encoder, ae_decoder, mel_spec):
        m.eval().requires_grad_(False)
    # KL reference: frozen copies of the starting TE and VF, copied together so a projected style key stays tied.
    te_ref, vf_ref = copy.deepcopy((te, vf))
    vf.requires_grad_(True)
    tied = te.speech_prompted_text_encoder.style_key is not None
    lang_tags = bool(full.get("lang_tags", False) or base.get("lang_tags", 0))
    params = list(vf.parameters())
    print(f"[grpo] VF full fine-tune: {sum(p.numel() for p in params) / 1e6:.2f} M params, tied style key {tied}")
    opt = torch.optim.AdamW(params, lr=cfg.lr, betas=(0.9, 0.999), weight_decay=1e-4)
    n_groups = cfg.prompts_per_iter * cfg.prompt_repeat
    ups = max(1, min(cfg.updates_per_iter, n_groups))
    total = cfg.iters * ups
    lr_schedule = getattr(cfg, "lr_schedule", None)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 1.0 if lr_schedule == "constant" else max(0.0, 1.0 - s / total))
    ema = {k: v.detach().clone() for k, v in vf.state_dict().items()} if cfg.ema > 0 else None
    start = 1
    if cfg.resume:
        rs = torch.load(cfg.resume, map_location="cpu", weights_only=False, mmap=zipfile.is_zipfile(cfg.resume))
        expected = getattr(cfg, "resume_iter", None)
        if expected is not None and rs["iter"] != expected:
            raise ValueError(f"{cfg.resume}: saved iteration {rs['iter']}, requested {expected}")
        vf.load_state_dict(rs["vf"])
        opt.load_state_dict(rs["opt"])
        lr_schedule = lr_schedule or rs.get("lr_schedule", "linear")
        sched.load_state_dict(rs["sched"])
        if lr_schedule == "constant":
            for group in opt.param_groups:
                group["initial_lr"] = group["lr"] = cfg.lr
            sched.base_lrs = [cfg.lr] * len(opt.param_groups)
        if ema is not None and rs.get("ema"):
            ema = {k: v.to(dev) for k, v in rs["ema"].items()}
        start = rs["iter"] + 1
        print(f"[grpo] resumed {cfg.resume} at iteration {rs['iter']}")
        del rs

    cfg.lr_schedule = lr_schedule or "linear"

    # ---- prompts and references from the dataset CSV, through the T2L dataset's text pipeline
    ds = Text2LatentDataset(cfg.data, sample_rate=sr, hop_length=hop,
                            affricate_ligatures=bool(full.get("affricate_ligatures", False)))
    df = ds.df
    asr_metric = getattr(cfg, "asr_metric", "wer")
    w_wer = getattr(cfg, "w_wer", 0.0)
    if w_wer and (asr is not None or asr_metric != "cer"):
        raise ValueError("--w_wer requires Parakeet and --asr_metric cer")
    score_asr = cfg.w_asr > 0 or w_wer > 0
    report_asr_metrics = asr is None and score_asr
    asrs = queue.Queue()                                       # one ASR model per scoring worker
    if report_asr_metrics:
        if cfg.asr_text_col not in df.columns:
            raise ValueError(f"the ASR reward needs the words of each row: no '{cfg.asr_text_col}' column in {cfg.data}")
        for _ in range(cfg.score_workers):
            asrs.put(ParakeetASR(cfg.asr_model, cfg.score_device or cfg.device))
    else:
        for _ in range(cfg.score_workers):
            asrs.put(asr)
    targets = df[cfg.asr_text_col].fillna("").astype(str).str.strip().tolist() if cfg.asr_text_col in df.columns \
        else df["text"].tolist()
    fixed_sim_scale = getattr(cfg, "sim_fixed_scale", False) and bool(cfg.w_sim)
    sim_fn = SpeakerSim(cfg.score_device or cfg.device) if cfg.w_sim else None
    mos_fn = DNSMOS(cfg.score_device or cfg.device) if cfg.w_mos > 0 else None
    w_utmos = getattr(cfg, "w_utmos", 0.0)
    w_distill_mos = getattr(cfg, "w_distill_mos", 0.0)
    w_sheet_mos = getattr(cfg, "w_sheet_mos", 0.0)
    w_proxymos = getattr(cfg, "w_proxymos", 0.0)
    quality_bs = getattr(cfg, "quality_bs", 4)
    quality_models = []
    if w_utmos:
        quality_models.append(("utmos22", w_utmos, UTMOS22(cfg.score_device or cfg.device)))
    if w_distill_mos:
        quality_models.append(("distill_mos", w_distill_mos, DistillMOS(cfg.score_device or cfg.device)))
    if w_sheet_mos:
        quality_models.append(("sheet_mos", w_sheet_mos, SheetMOS(cfg.score_device or cfg.device)))
    if getattr(cfg, "w_utmosv2", 0.0):
        from training.rl.utmosv2_cuda import UTMOSv2
        quality_models.append(("utmosv2", cfg.w_utmosv2, UTMOSv2(cfg.score_device or cfg.device)))
    if w_proxymos:
        quality_models.append(("proxymos", w_proxymos, ProxyMOS(cfg.score_device or cfg.device)))
    rng = random.Random(cfg.seed)                             # the reference pool and hard cases: fixed by the seed
    by_spk = {}
    for i, s in enumerate(df["speaker_id"].tolist()):
        by_spk.setdefault(s, []).append(i)
    spks = sorted(by_spk)
    rng.shuffle(spks)
    refs = []
    with torch.no_grad():
        for s in spks:
            if len(refs) >= cfg.ref_pool:
                break
            first_ref = len(refs)
            n = 0
            for i in rng.sample(by_spk[s], len(by_spk[s])):
                if n >= cfg.ref_pool_per_spk or len(refs) >= cfg.ref_pool:
                    break
                wav = ds._load_wav_by_index(i)
                if not 3.0 <= wav.numel() / sr <= 10.0:
                    continue
                z = compress_latents(ae_encoder(mel_spec(wav[None].to(dev))), factor=ccf)
                z = ((z - mean) / std) * ns
                z_len = torch.tensor([z.shape[2]], device=dev)
                z_ref, ref_mask = build_reference_only(z, z_len, dev, cfg.ref_max_frames)
                z_dp, dp_mask = build_reference_only(z, z_len, dev, cfg.dp_ref_max_frames or cfg.ref_max_frames)
                s_dp = dp.ref_encoder(z_dp, mask=dp_mask).reshape(1, dp.ref_encoder.num_queries, dp.ref_encoder.query_dim)
                refs.append(dict(row=i, style_ttl=ref_enc(z_ref, mask=ref_mask), style_dp=s_dp,
                                 ecapa=sim_fn.embed(wav.numpy(), sr)[0] if sim_fn is not None else None))
                n += 1
            if sim_fn is not None and (fixed_sim_scale or getattr(cfg, "sim_reference_floor", False)) and n:
                speaker_refs = refs[first_ref:]
                target, ceiling, spread = sim_fn.reference_target([ref["ecapa"] for ref in speaker_refs])
                for ref in speaker_refs:
                    ref.update(ecapa=target, sim_ceiling=ceiling, sim_scale=max(spread, 0.01))
                print(f"[grpo] ECAPA {s}: {n} references, similarity reward saturates at {ceiling:.4f}, reference std {spread:.4f}")
    ref_rows = {r["row"] for r in refs}
    rows = [i for i in range(len(df)) if i not in ref_rows]   # a reference clip is never also a prompt
    if score_asr:
        rows = [i for i in rows if targets[i]]                 # the WER reward needs each prompt's words
    has_text = cfg.asr_text_col in df.columns                 # the hard cases repeat the same words in the ASR text

    def to_ids(ipa, lang):
        ids = text_to_indices(ipa, lang=lang)
        return wrap_lang_tags(ids, lang) if lang_tags else ids

    left = df["left_context"].fillna("").tolist() if "left_context" in df else [""] * len(df)
    texts = df["text"].tolist()
    langs = df["lang"].tolist()
    if cfg.text_only:
        numeric = re.compile(r"\d|\b[IVXLCDM]{2,}\b")
        rows = [i for i in rows if not any(numeric.search(t) for t in (texts[i], targets[i], left[i]))]
    prompts_pool = [(texts[i], targets[i], langs[i], left[i]) for i in rows]
    prompts_pool = [p for p in prompts_pool if len(to_ids(p[0], p[2])) <= cfg.max_tokens]
    if not prompts_pool or not refs:
        raise ValueError(f"{len(prompts_pool)} prompts within --max_tokens {cfg.max_tokens} and {len(refs)} 3-10 s "
                         "references")
    print(f"[grpo] {len(prompts_pool)} prompts, {len(refs)} references ({len(spks)} speakers), lang tags {lang_tags}")
    del ds, df, texts, langs, targets, left, rows, by_spk
    rng = random.Random(cfg.seed + start)

    cached_ids = lru_cache(maxsize=8192)(to_ids)

    @lru_cache(maxsize=8192)
    def history_ids(previous):
        from training.data.text_vocab import normalize_text
        return text_to_indices(normalize_text(previous))[-te.context_chars:]

    def pick_prompt():
        for _ in range(100):                                   # a hard case can exceed --max_tokens: draw again
            ipa, target, lang, previous = rng.choice(prompts_pool)
            kind = "row"
            if rng.random() < cfg.hard_frac and len(ipa.split()) >= 3:
                kind, ipa, text = hard_variant(ipa, target if has_text else None, rng.choice(("lwr", "smr", "gsr")), rng)
                target = text if has_text else ipa
            ids = cached_ids(ipa, lang)
            if len(ids) <= cfg.max_tokens:
                return dict(ids=ids, target=target, lang=lang, previous=previous, kind=kind, ref=rng.choice(refs))
        ipa, target, lang, previous = rng.choice(prompts_pool)          # every draw too long: a plain prompt (always fits)
        return dict(ids=cached_ids(ipa, lang), target=target, lang=lang, previous=previous, kind="row", ref=rng.choice(refs))

    @torch.no_grad()
    def rollout(pr):
        ref = pr["ref"]
        ids = torch.tensor([pr["ids"]], dtype=torch.long, device=dev)
        tmask = torch.ones(1, 1, ids.shape[1], device=dev)
        dur = torch.exp(dp(ids, text_mask=tmask, style_dp=ref["style_dp"], return_log=True)).float().view(1)
        lmask = get_latent_mask((dur * sr).long(), hop, ccf)
        ctx = None
        if pr["previous"] and te.context_chars and base.get("text_audio_history"):
            prev = history_ids(pr["previous"])
            ctx = pack_context([(ids.new_tensor(prev), ids[0], ids[0, :0])])
        h = te(ids, ref["style_ttl"], text_mask=tmask, context=ctx)
        h_ref = te_ref(ids, ref["style_ttl"], text_mask=tmask, context=ctx)
        n_steps, window = fg.sample_window(rng, cfg.steps_min, cfg.steps_max, cfg.smin_lo, cfg.smin_hi, cfg.sde_steps)
        rollout_bs = getattr(cfg, "rollout_bs", None) or local_g
        waves, trajectories = [], []
        for offset in range(0, local_g, rollout_bs):
            size = min(rollout_bs, local_g - offset)
            x, traj = fg.rollout(vf, h, ref["style_ttl"], lmask, tmask, size, ld * ccf,
                                 n_steps, window, cfg.noise_level, gen, cfg.rollout_cfg, uncond)
            if rollout_bs < local_g:
                for step in traj:
                    for key in ("x", "x_next", "logp"):
                        step[key] = step[key].cpu()
            trajectories.append(traj)
            for batch in x.split(cfg.decode_bs):
                z = decompress_latents((batch / ns) * std + mean, factor=ccf, target_channels=ld)
                waves.append(ae_decoder(z).reshape(len(batch), -1).float().cpu().numpy())
        wav = np.concatenate(waves) if len(waves) > 1 else waves[0]
        traj = trajectories[0]
        if len(trajectories) > 1:
            traj = [
                dict(k=step[0]["k"], dt=step[0]["dt"], **{
                    key: torch.cat([part[key] for part in step])
                    for key in ("x", "x_next", "logp")
                })
                for step in zip(*trajectories)
            ]
        return dict(h=h, h_ref=h_ref, tmask=tmask, lmask=lmask, traj=traj, wav=wav, n_steps=n_steps)

    trace_scoring = os.environ.get("GRPO_TRACE_SCORING") == "1"

    def trace(it, group, stage):
        if trace_scoring:
            print(f"[grpo] rank={rank} it={it} group={group} {stage}", flush=True)

    def score(pr, wav, it, group):
        trace(it, group, "start ASR")
        a = asrs.get()                                         # this worker's own ASR model
        try:
            if not score_asr:
                wer = cer = np.zeros(len(wav))
            elif isinstance(a, ParakeetASR):
                wer, cer = a.score_group_metrics(wav, sr, pr["target"])
            else:
                wer = cer = np.array([a(w, sr, pr["target"], pr["lang"]) for w in wav])
        finally:
            asrs.put(a)
        trace(it, group, "start ECAPA")
        # ECAPA scores the whole group, but its activation memory scales with batch size.
        sim = np.concatenate([
            sim_fn(wav[offset:offset + 8], sr, pr["ref"]["ecapa"], pr["ref"].get("sim_ceiling"))
            for offset in range(0, len(wav), 8)
        ]) if sim_fn is not None else np.zeros(len(wav))
        trace(it, group, "start DNSMOS")
        mos = mos_fn.score_group(wav, sr) if mos_fn else np.zeros(len(wav))
        extra_scores = []
        for name, _, model in quality_models:
            trace(it, group, f"start {name}")
            extra_scores.append(np.concatenate([
                model.score_group(wav[i:i + quality_bs], sr) for i in range(0, len(wav), quality_bs)
            ]))
        trace(it, group, "scores ready")
        if cfg.w_noise_burst:
            bursts = []
            for i in range(0, len(wav), quality_bs):
                batch = torch.as_tensor(wav[i:i + quality_bs], device=scoring_device)
                bursts.append(clipped_noise_burst(batch, sr).cpu().numpy())
            extra_scores.append(np.concatenate(bursts))
        if fixed_sim_scale:
            # sim already saturates at the reference threshold. Gather both quantities
            # because each group may have a different speaker and calibration.
            deficit = np.maximum(pr["ref"]["sim_ceiling"] - sim, 0)
            extra_scores.extend((deficit, -deficit / pr["ref"]["sim_scale"]))
        return wer, cer, sim, mos, *extra_scores

    def save_checkpoint(it):
        sd = {k: v.detach().cpu().clone() for k, v in (ema or vf.state_dict()).items()}
        ck = {k: v for k, v in base.items() if k not in ("optimizer", "scheduler")}
        ck["vf_estimator"] = sd
        if tied:                                               # the text encoder's key is the trained VF tile
            ck["text_encoder"] = dict(base["text_encoder"], **{"speech_prompted_text_encoder.style_key": sd["tile"]})
        ck["global_step"] = int(base.get("global_step", 0)) + it
        ck["grpo"] = dict(iter=it, base_step=int(base.get("global_step", 0)), ema=cfg.ema, config=vars(cfg))
        path = os.path.join(cfg.out, f"ckpt_step_{ck['global_step']}.pt")
        torch.save(ck, path + ".tmp")
        os.replace(path + ".tmp", path)
        print(f"[grpo] saved {path}")

    def save_state(it):
        state_path = os.path.join(cfg.out, "train_state.pt")
        torch.save(dict(vf=vf.state_dict(), ema=ema, opt=opt.state_dict(), sched=sched.state_dict(), lr_schedule=cfg.lr_schedule, iter=it, config=vars(cfg)),
                   state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)
        print(f"[grpo] saved {state_path} (iteration {it})")

    @torch.no_grad()
    def ema_update():
        for k, v in vf.state_dict().items():
            if v.is_floating_point():
                ema[k].mul_(cfg.ema).add_(v, alpha=1.0 - cfg.ema)
            else:
                ema[k].copy_(v)

    gen = torch.Generator(device=dev).manual_seed(cfg.seed + start)
    run = init_wandb_for_ranks(cfg, start, rank, world, dev)
    log = open(os.path.join(cfg.out, "grpo_log.jsonl"), "a", encoding="utf-8") if rank == 0 else None
    scoring_device = torch.device(cfg.score_device or cfg.device)
    pool = ThreadPoolExecutor(max_workers=cfg.score_workers,
                              initializer=torch.cuda.set_device if scoring_device.type == "cuda" else None,
                              initargs=(scoring_device,) if scoring_device.type == "cuda" else ())
    serial_scoring = getattr(cfg, "serial_scoring", False)
    save_state_every = getattr(cfg, "save_state_every", None) or cfg.save_every
    for it in range(start, cfg.iters + 1):
        if world > 1:
            seed = cfg.seed + it * world + rank
            rng.seed(seed - rank % ranks_per_prompt)  # shared prompt, reference and SDE window
            gen.manual_seed(seed)
        t0 = time.time()
        prompts = [pr for pr in (pick_prompt() for _ in range(cfg.prompts_per_iter)) for _ in range(cfg.prompt_repeat)]
        rolls, futs = [], []
        for group, pr in enumerate(prompts):                    # Eq. 12 normalises over the whole iteration
            trace(it, group, "start rollout")
            ro = rollout(pr)
            future = pool.submit(score, pr, ro.pop("wav"), it, group)
            futs.append(future)
            if serial_scoring:
                # A reward runtime can capture a CUDA graph on its worker thread.
                # Wait before launching eager decoder operations on this device.
                future.result()
            rolls.append(ro)
        scores = [f.result() for f in futs]
        local_scores = np.stack(scores)  # [groups, metrics, samples]
        if world > 1:
            local = torch.as_tensor(local_scores, device=dev).contiguous()
            gathered = local.new_empty((world * n_groups, *local.shape[1:]))
            trace(it, "-", "enter score gather")
            dist.all_gather_into_tensor(gathered, local)
            trace(it, "-", "score gather complete")
            local_scores = gathered.cpu().numpy()
        # Gather order: rank, prompt, metric, local sample. Group sibling ranks by prompt.
        teams = world // ranks_per_prompt
        num_metrics = local_scores.shape[1]
        scores_by_team = local_scores.reshape(teams, ranks_per_prompt, n_groups, num_metrics, local_g)
        metrics_by_prompt = scores_by_team.transpose(3, 0, 2, 1, 4).reshape(num_metrics, teams * n_groups, cfg.G)
        wer, cer, sim, mos, *quality_scores = metrics_by_prompt
        sim_penalty = None
        if fixed_sim_scale:
            *quality_scores, sim_deficit, sim_penalty = quality_scores
        fixed_reward = 0.0
        if cfg.w_noise_burst:
            *quality_scores, burst = quality_scores
            fixed_reward = -cfg.w_noise_burst * burst
        extra_rewards = [(weight, values) for (_, weight, _), values in zip(quality_models, quality_scores)]
        if w_wer:
            extra_rewards.append((w_wer, -wer))
        err = cer if asr_metric == "cer" else wer
        adv, _ = fg.advantages(sim, err, mos, cfg.w_sim, cfg.w_asr, cfg.w_mos, extra_rewards=extra_rewards,
                               sim_penalty=sim_penalty, fixed_reward=fixed_reward)
        team, member = divmod(rank, ranks_per_prompt)
        team_adv = adv.reshape(teams, n_groups, cfg.G)[team]
        rank_adv = team_adv[:, member * local_g:(member + 1) * local_g]
        batch = list(zip(prompts, rolls, rank_adv, np.all(np.isclose(team_adv, 0), axis=1)))
        st = dict(loss=0.0, kl=0.0, clipfrac=0.0, ratio=0.0, n=0, skipped=0)
        gn = torch.zeros(())
        for chunk in (batch[i::ups] for i in range(ups)):     # later chunks are slightly off-policy
            opt.zero_grad(set_to_none=True)
            used = 0
            for pr, ro, a, skip in chunk:
                if skip:                          # zero-std group: discarded
                    st["skipped"] += 1
                    continue
                s = fg.ppo_backward(vf, vf_ref, ro["h"], pr["ref"]["style_ttl"], ro["lmask"], ro["tmask"], ro["traj"],
                                    a, cfg.clip, cfg.beta, cfg.noise_level, cfg.micro_batch, 1.0 / len(chunk),
                                    h_ref=ro["h_ref"], adv_clip=cfg.adv_clip, cfg=cfg.rollout_cfg, uncond=uncond)
                used += 1
                for k in ("loss", "kl", "clipfrac", "ratio"):
                    st[k] += s[k]
            st["n"] += used
            step_required = sync_gradients(params) if world > 1 else used > 0
            if step_required:
                gn = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                opt.step()
                if ema is not None:
                    ema_update()
            sched.step()
        if world > 1:
            metrics = torch.tensor(list(st.values()), dtype=torch.float64, device=dev)
            dist.all_reduce(metrics)
            st.update(zip(st, metrics.tolist()))
        if rank != 0:
            continue
        n = max(1, st["n"])
        rec = dict(it=it, world_size=world, groups=n_groups * teams, sec=round(time.time() - t0, 1), err=float(err.mean()),
                   loss=st["loss"] / n, kl=st["kl"] / n, clipfrac=st["clipfrac"] / n, ratio=st["ratio"] / n,
                   grad_norm=float(gn), lr=opt.param_groups[0]["lr"], skipped=st["skipped"] / ranks_per_prompt,
                   kinds=[p["kind"] for p in prompts], n_steps=[r["n_steps"] for r in rolls])
        if sim_fn is not None:
            rec["sim"] = float(sim.mean())
        if fixed_sim_scale:
            below = sim_deficit > 0
            rec["sim_below_fraction"] = float(below.mean())
            rec["sim_mean_deficit_below"] = float(sim_deficit[below].mean()) if below.any() else 0.0
        if cfg.w_noise_burst:
            rec.update(noise_burst_mean=float(burst.mean()), noise_burst_fraction=float((burst > 0).mean()))
        if mos_fn is not None:
            rec["mos"] = float(mos.mean())
        for (name, _, _), values in zip(quality_models, quality_scores):
            rec[name] = float(values.mean())
        if report_asr_metrics:
            rec.update(wer=float(wer.mean()), cer=float(cer.mean()))
            if asr_metric == "cer" and cfg.w_asr > 0 and not (cfg.w_sim or cfg.w_mos or quality_models or w_wer):
                skipped = np.all(np.isclose(adv, 0), axis=1)
                perfect = np.all(cer == 0, axis=1)
                rec.update(skipped_cer_zero=int((skipped & perfect).sum()),
                           skipped_cer_nonzero=int((skipped & ~perfect).sum()),
                           cer_best_of_group=float(cer.min(axis=1).mean()))
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if run is not None:
            log_iteration(run, rec)
        sim_status = f" sim {rec['sim']:.4f}" if sim_fn is not None else ""
        mos_status = f" mos {rec['mos']:.2f}" if mos_fn is not None else ""
        print(f"[grpo] it {it}: err {rec['err']:.4f}{sim_status}{mos_status} loss {rec['loss']:+.2e} "
              f"kl {rec['kl']:.2e} ratio {rec['ratio']:.5f} clip {rec['clipfrac']:.2f} gn {rec['grad_norm']:.2e} "
              f"lr {rec['lr']:.2e} skip {rec['skipped']} {rec['sec']} s", flush=True)
        if it % cfg.save_every == 0 or it == cfg.iters:
            save_checkpoint(it)
        if it % save_state_every == 0 or it == cfg.iters:
            save_state(it)
    pool.shutdown()
    if log is not None:
        log.close()
    if run is not None:
        run.finish()

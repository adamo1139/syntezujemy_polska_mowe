"""Mine independent GRPO T2L rollouts on one host. Run with torchrun, then merge."""
import argparse
import csv
import copy
import fcntl
import hashlib
import json
import os
import random
from functools import lru_cache
from pathlib import Path

import soundfile as sf
import torch

import syntezuj as syn
from bluecodec.autoencoder.latent_decoder import LatentDecoder1D
from training.rl.flow_grpo import vf_cond
from training.rl.rewards import clipped_noise_burst_frames
from training.t2l.sampling import sample_noisy_latent
from training.utils import decompress_latents


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    tmp.replace(path)


def input_identity(path):
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def rollout_seeds(job, batch, start, randomize):
    positions = range(job * batch, (job + 1) * batch)
    if not randomize:
        return range(start + positions.start, start + positions.stop)
    if positions.stop > 2**32:
        raise ValueError("Random seed space exhausted")
    # Keyed Feistel permutation: distinct 32-bit seeds across all GPUs and restarts.
    key = hashlib.sha256(str(start).encode()).digest()
    seeds = []
    for pos in positions:
        left, right = divmod(pos, 65536)
        for rnd in range(6):
            data = bytes([rnd]) + right.to_bytes(2, "big")
            digest = hashlib.blake2s(data, key=key, digest_size=2).digest()
            left, right = right, left ^ int.from_bytes(digest, "big")
        seeds.append((left << 16) | right)
    return seeds


def training_texts(path, eval_phrases):
    excluded = {syn.normalize_text(text) for text in eval_phrases}
    unique = {}
    with path.open(encoding="utf-8-sig", newline="") as src:
        rows = csv.DictReader(src)
        fields = rows.fieldnames or []
        column = next((name for name in ("whisper_phonemes", "text") if name in fields), None)
        if column is None:
            raise ValueError(f"{path}: expected whisper_phonemes or text, found {fields}")
        for row in rows:
            text = (row[column] or "").strip()
            if text and text not in unique and syn.normalize_text(text) not in excluded:
                unique[text] = None
    if not unique:
        raise ValueError(f"{path}: no training prompts")
    return list(unique)


class Renderer:
    def __init__(self, args, device):
        cfg = json.loads(args.config.read_text())
        self.texts = (training_texts(args.prompt_csv, cfg["eval_phrases"])
                      if args.prompt_csv else cfg["eval_phrases"])
        self.lang_tags = cfg.get("lang_tags", False)
        ttl = cfg["ttl"]
        self.factor = ttl["chunk_compress_factor"]
        self.channels = ttl["latent_dim"]
        self.scale = ttl["normalizer"]["scale"]
        self.device = device
        syn.set_audio_format(48000, 512)
        self.te, re, vf, uc, self.dp, enc, dec, mel, _ = syn.build_models(
            ttl, cfg["ae"], 48000, torch.device("cpu"), dp_ckpt_path=str(args.dp), dp_cfg=cfg["dp"])
        dec = syn.wczytaj_kodek(args.ae, enc, dec, "cpu")
        self.decoders = [("combined" if args.ae.resolve() == args.ckpt.resolve() else "wsm", dec.to(device).eval())]
        if args.second_decoder:
            ck = torch.load(args.second_decoder, weights_only=True, map_location="cpu", mmap=True)
            other = LatentDecoder1D(ck["ae_config"]["decoder"])
            other.load_state_dict(ck["decoder"])
            self.decoders.append(("second", other.to(device).eval()))
        syn.wczytaj_t2l(args.ckpt, self.te, re, vf, uc)
        # VF and TE share a style key; keep an independent CPU text encoder.
        self.te = copy.deepcopy(self.te)
        self.vf = vf.to(device).eval()
        stats = torch.load(args.stats, weights_only=True, map_location="cpu")
        mean, std = (stats[k].reshape(1, -1, 1) for k in ("mean", "std"))
        ref, sr = sf.read(args.ref, dtype="float32", always_2d=True)
        wave = syn.codec_pcm16_mono(torch.from_numpy(ref), sr, 48000)[None]
        z = (syn.compress_latents(enc(mel(wave)), factor=self.factor) - mean) / std * self.scale
        z, mask = syn.build_reference_only(z, torch.tensor([z.size(-1)]), "cpu", max_frames=256)
        self.style = re(z, mask=mask)
        self.dpstyle = self.dp.ref_encoder(z, mask=mask).reshape(1, 8, 16)
        self.gpu_style = self.style.to(device)
        self.mean, self.std = mean.to(device), std.to(device)

    @lru_cache(maxsize=64)
    def condition(self, n):
        ids = syn.text_to_indices_multilang(syn.normalize_text(self.texts[n-1]), base_lang="pl")
        if self.lang_tags:
            ids = syn.wrap_lang_tags(ids, "pl")
        ids = torch.tensor(ids)[None]
        tm = torch.ones(1, 1, ids.size(1))
        dur = self.dp(ids, text_mask=tm, style_dp=self.dpstyle, return_log=True).exp()
        return self.te(ids, self.style, text_mask=tm).to(self.device), tm.to(self.device), dur

    def generate(self, n, seeds):
        h, tm, duration = self.condition(n)
        samples = []
        for seed in seeds:
            torch.default_generator.manual_seed(seed)
            x, mask = sample_noisy_latent(duration, 48000, 512, self.factor, self.channels, "cpu")
            samples.append(x)
        x, mask = torch.cat(samples).to(self.device), mask.to(self.device)
        for i in range(16):
            v = vf_cond(self.vf, x * mask, h, self.gpu_style, mask, tm, i / 16)
            x = (x + v * mask / 16) * mask
        return decompress_latents(x / self.scale * self.std + self.mean, self.factor, self.channels)


def committed_count(out):
    return sum(1 for _ in out.glob("rank_*/p*.pt"))


def save_hits(folder, renderer, n, seeds, latent, target, cutoff):
    found = 0
    best = {}
    for label, decoder in renderer.decoders:
        raw = decoder(latent).flatten(1)
        pcm = (raw * 32768).floor().clamp(-32768, 32767) / 32768
        scores, frames = clipped_noise_burst_frames(pcm, 48000).max(-1)
        for i in torch.where(scores >= cutoff)[0].tolist():
            center = int(frames[i]) * 240
            raw_peak = float(raw[i, max(0, center-480):center+480].abs().max())
            if raw_peak < 1.5:
                continue
            score = float(scores[i])
            if i not in best or score > best[i][0]:
                best[i] = (score, center, raw_peak, label, pcm[i].cpu().numpy())
    if best:
        # A committed .pt is the source of truth, including files from the old miner.
        with (folder.parent / "target.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            total = committed_count(folder.parent)
            for i, (score, center, peak, label, wave) in sorted(best.items()):
                if total + found >= target:
                    break
                seed = seeds[i]
                stem = f"p{n:02}_s{seed}"
                path = folder / (stem + ".pt")
                if path.exists():
                    continue
                case = dict(prompt=n, text=renderer.texts[n-1], seed=seed, center=center, score=score,
                            raw_peak=peak, decoder=label, latent=latent[i:i+1].cpu().contiguous().clone())
                sf.write(folder / (stem + ".flac"), wave, 48000, subtype="PCM_16")
                torch.save(case, path.with_suffix(".tmp"))
                path.with_suffix(".tmp").replace(path)
                found += 1
    return found


def mine(args):
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world != int(os.environ.get("LOCAL_WORLD_SIZE", world)):
        raise ValueError("Use one host")
    folder = args.out / f"rank_{rank:02}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ident = dict(version=1, world=world, target=args.target, batch=args.batch, decode_bs=args.decode_bs,
                     start=args.start_seed, min_score=args.min_score, ckpt=input_identity(args.ckpt),
                     ae=input_identity(args.ae), second=input_identity(args.second_decoder) if args.second_decoder else None,
                     config=input_identity(args.config), stats=input_identity(args.stats),
                     dp=input_identity(args.dp), ref=input_identity(args.ref))
        if args.samples_per_prompt:
            ident["samples_per_prompt"] = args.samples_per_prompt
        if args.prompt_csv:
            ident["prompt_csv"] = input_identity(args.prompt_csv)
        if args.random_seeds:
            ident["random_seeds"] = True
        settings = folder / "settings.json"
        if settings.exists() and json.loads(settings.read_text()) != ident:
            raise ValueError(f"Different run settings in {folder}; use a fresh --out")
        atomic_json(settings, ident)
        count = sum(1 for _ in folder.glob("p*.pt"))
        total = committed_count(args.out)
        print(f"GPU {rank}: global {total}/{args.target}, local {count}", flush=True)
        if total >= args.target:
            return
        torch.cuda.set_device(rank)
        torch.set_float32_matmul_precision("high")
        renderer = Renderer(args, torch.device("cuda", rank))
        progress = folder / "progress.json"
        block = json.loads(progress.read_text())["next"] if progress.exists() else 0
        # Bias prompt selection, never the seed or the Gaussian draw.
        frequent = [n for n in (8, 22, 20, 9, 5) if n <= len(renderer.texts)]
        if args.prompt_csv:
            order = list(range(1, len(renderer.texts) + 1))
            random.Random(args.start_seed).shuffle(order)
            print(f"GPU {rank}: {len(order)} distinct training texts", flush=True)
        while total < args.target:
            job = block * world + rank
            cycle, position = divmod(job, 3)
            if args.prompt_csv:
                if args.samples_per_prompt:
                    index = job // (args.samples_per_prompt // args.batch)
                    if index >= len(order):
                        atomic_json(progress, {"next": block, "confirmed": count, "exhausted": True})
                        break
                    n = order[index]
                else:
                    n = order[job % len(order)]
            elif position and frequent:
                n = frequent[(2 * cycle + position - 1) % len(frequent)]
            else:
                n = 1 + cycle % len(renderer.texts)
            seeds = rollout_seeds(job, args.batch, args.start_seed, args.random_seeds)
            z = renderer.generate(n, seeds)
            for i in range(0, len(z), args.decode_bs):
                added = save_hits(folder, renderer, n, seeds[i:i+args.decode_bs], z[i:i+args.decode_bs],
                                  args.target, args.min_score)
                count += added
                if added:
                    total = committed_count(args.out)
                if total >= args.target:
                    break
            block += 1
            if block % 16 == 0 or total >= args.target:
                total = committed_count(args.out)
                atomic_json(progress, {"next": block, "confirmed": count})
            if block % 128 == 0 or total >= args.target:
                print(f"GPU {rank}: global {total}/{args.target}, local {count}, {block*args.batch} generated", flush=True)


def merge(args):
    folders = sorted(args.out.glob("rank_*"))
    settings = [json.loads((d/"settings.json").read_text()) for d in folders]
    if not settings or len(settings) != settings[0]["world"] or any(s != settings[0] for s in settings):
        raise ValueError("Missing or incompatible mining shards")
    expected = settings[0]["target"]
    val = torch.load(args.val_bank, weights_only=True, map_location="cpu")["val"]
    holdout = {(r["prompt"], r["seed"]) for r in val}
    train, seen = [], set()
    for folder in folders:
        for path in sorted(folder.glob("p*.pt")):
            case = torch.load(path, weights_only=True, map_location="cpu")
            key = case["prompt"], case["seed"]
            if case["seed"] in seen or key in holdout or not path.with_suffix(".flac").is_file():
                raise ValueError(f"Duplicate, validation leak, or missing audio: {path}")
            seen.add(case["seed"])
            case["audio"] = str(path.with_suffix(".flac").relative_to(args.out))
            train.append(case)
    exhausted = settings[0].get("samples_per_prompt") and all(
        (folder / "progress.json").exists() and json.loads((folder / "progress.json").read_text()).get("exhausted")
        for folder in folders)
    if len(train) != expected and not exhausted:
        raise ValueError(f"Found {len(train)} events; expected {expected}")
    path = args.out/"burst_latents.pt"
    torch.save({"train": train, "val": val}, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    with (args.out/"events.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=["prompt", "text", "seed", "center", "score", "raw_peak", "decoder", "audio"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(train)
    print(f"{path}: {len(train)} independent events, {len(val)} held-out cases")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true", help="Reuse saved mining inputs and parameters from --out")
    p.add_argument("--merge", action="store_true")
    p.add_argument("--target", type=int, default=500)
    p.add_argument("--random_seeds", action="store_true", help="Permute rollout seeds without replacement, keyed by --start_seed")
    p.add_argument("--start_seed", type=int, default=1000000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--decode_bs", type=int, default=4)
    p.add_argument("--min_score", type=float, default=.1)
    p.add_argument("--samples_per_prompt", type=int, help="Draw this many seeds per CSV prompt in one pass, stopping early at the shared target")
    p.add_argument("--prompt_csv", type=Path, help="Mine distinct texts from the training CSV instead of eval phrases")
    p.add_argument("--config", type=Path, default="config/polski_100m_kontynuacja.json")
    p.add_argument("--dp", type=Path, default="../modele/dp_v3/duration_predictor_wsm.pt")
    p.add_argument("--stats", type=Path, default="../modele/stats.pt")
    p.add_argument("--ref", type=Path, default="../glosy/poziomka_dluga.wav")
    p.add_argument("--val_bank", type=Path, default="probki/grpo10000_burst_latents.pt")
    p.add_argument("--ckpt", type=Path)
    p.add_argument("--ae", type=Path)
    p.add_argument("--second_decoder", type=Path)
    args = p.parse_args()
    if args.resume:
        files = sorted(args.out.glob("rank_*/settings.json"))
        if not files:
            p.error("--resume requires existing rank settings under --out")
        saved = json.loads(files[0].read_text())
        if any(json.loads(path.read_text()) != saved for path in files[1:]):
            p.error("Incompatible saved rank settings")
        if int(os.environ.get("WORLD_SIZE", 1)) != saved["world"]:
            p.error(f"Resume with {saved['world']} workers")
        for key in ("ckpt", "ae", "dp", "stats", "config", "ref"):
            setattr(args, key, Path(saved[key][0]))
        args.samples_per_prompt = saved.get("samples_per_prompt")
        args.prompt_csv = Path(saved["prompt_csv"][0]) if "prompt_csv" in saved else None
        args.second_decoder = Path(saved["second"][0]) if saved["second"] else None
        args.random_seeds = saved.get("random_seeds", False)
        args.start_seed = saved["start"]
        for key in ("batch", "decode_bs", "target", "min_score"):
            setattr(args, key, saved[key])
    if args.merge:
        merge(args)
    else:
        if not args.ckpt or not args.ae or min(args.batch,args.decode_bs,args.target)<=0 or not 0<args.min_score<=1 or args.start_seed<0:
            p.error("Supply --ckpt, --ae and positive sizes; --min_score must be in (0,1]")
        if args.samples_per_prompt is not None and (not args.prompt_csv or args.samples_per_prompt <= 0 or args.samples_per_prompt % args.batch):
            p.error("--samples_per_prompt requires --prompt_csv and a positive multiple of --batch")
        with torch.inference_mode():
            mine(args)

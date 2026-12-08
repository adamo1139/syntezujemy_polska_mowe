import argparse
import os
import glob
from pathlib import Path

import torch.distributed as dist

import torch

from training.rl.train_grpo import train_grpo


def main():
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--resume_run", help="Run directory or quoted glob; inherit saved settings and resume its rolling state")
    selected, remaining = selector.parse_known_args()
    p = argparse.ArgumentParser(parents=[selector], description="FlowTTS-GRPO post-training of the T2L vector field (arXiv 2606.23190)")
    p.add_argument("--ckpt", help="T2L checkpoint to start from; also the KL reference (same on --resume)")
    p.add_argument("--config", help="tts.json the checkpoint was trained with")
    p.add_argument("--data", help="training metadata CSV: prompt texts and reference clips")
    p.add_argument("--ae_checkpoint")
    p.add_argument("--stats_path", help="latent stats the checkpoint was trained with")
    p.add_argument("--dp_ckpt", help="duration predictor checkpoint")
    p.add_argument("--out", help="directory for ckpt_step_*.pt, train_state.pt and grpo_log.jsonl")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--score_device", default=None, help="device of the reward models (default: --device)")
    p.add_argument("--resume", default=None, help="train_state.pt of an earlier run (pass that run's original --ckpt)")
    p.add_argument("--resume_iter", type=int, help="require the resume state to be from exactly this GRPO iteration")
    p.add_argument("--wandb", metavar="PROJECT", help="log iteration metrics to this Weights & Biases project")
    p.add_argument("--wandb_name", help="display name for the W&B run")
    p.add_argument("--seed", type=int, default=1234)
    # iteration (paper Sec 3.3)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--prompts_per_iter", type=int, default=16)
    p.add_argument("--prompt_repeat", type=int, default=4, help="groups per prompt (16 prompts x 4 x G 8 = 512 samples)")
    p.add_argument("--G", type=int, default=8, help="samples per prompt (the GRPO group)")
    p.add_argument("--ranks_per_prompt", type=int, default=1, help="split each group of G samples across this many ranks")
    p.add_argument("--updates_per_iter", type=int, default=8, help="optimizer steps per iteration")
    p.add_argument("--steps_min", type=int, default=5)
    p.add_argument("--steps_max", type=int, default=8)
    p.add_argument("--smin_lo", type=int, default=1, help="earliest SDE window start (0-based step)")
    p.add_argument("--smin_hi", type=int, default=3)
    p.add_argument("--sde_steps", type=int, default=2, help="SDE window size")
    p.add_argument("--noise_level", type=float, default=0.5, help="a in sigma_t = a sqrt((1 - t) / t)")
    p.add_argument("--rollout_cfg", type=float, default=1.0,
                   help="guidance scale of the rollouts and the update (1 = no CFG, as the paper)")
    # optimisation
    p.add_argument("--lr", type=float, default=1e-5, help="initial learning rate")
    p.add_argument("--lr_schedule", choices=("linear", "constant"),
                   help="default: linear for new training, saved schedule on resume")
    p.add_argument("--clip", type=float, default=1e-4)
    p.add_argument("--adv_clip", type=float, default=5.0, help="advantages clipped to +-adv_clip")
    p.add_argument("--beta", type=float, default=0.04, help="KL weight")
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--ema", type=float, default=0.99, help="EMA of the VF weights saved in ckpt_step_*.pt; 0 = off")
    p.add_argument("--micro_batch", type=int, default=4, help="samples per backward (memory only)")
    p.add_argument("--rollout_bs", type=int, help="maximum samples per sampler call")
    p.add_argument("--decode_bs", type=int, default=2, help="latents per AE decode (memory only)")
    # rewards (Sec 2.3, Eq. 12)
    p.add_argument("--sim_reference_floor", action="store_true", help="Reward similarity up to the lower quartile of same-speaker reference agreement")
    p.add_argument("--sim_fixed_scale", action="store_true",
                   help="Use a one-sided similarity penalty scaled by same-speaker reference spread (implies --sim_reference_floor)")
    p.add_argument("--w_noise_burst", type=float, default=0.0, help="Fixed penalty for clipped high-frequency bursts at 48 kHz")
    p.add_argument("--w_sim", type=float, default=1.0)
    p.add_argument("--w_asr", type=float, default=1.0)
    p.add_argument("--w_mos", type=float, default=0.4)
    p.add_argument("--w_utmos", type=float, default=0.0, help="UTMOS22 strong reward weight")
    p.add_argument("--w_utmosv2", type=float, default=0.0, help="UTMOSv2 fusion_stage3 reward weight (CUDA)")
    p.add_argument("--w_distill_mos", type=float, default=0.0, help="Distill-MOS reward weight (CUDA)")
    p.add_argument("--w_sheet_mos", type=float, default=0.0, help="SHEET BVCC WavLM Large reward weight (CUDA)")
    p.add_argument("--w_proxymos", type=float, default=0.0, help="ProxyMOS reward weight (CUDA)")
    p.add_argument("--quality_bs", type=int, default=4, help="batch size for additional MOS models")
    p.add_argument("--asr_metric", choices=("wer", "cer"), default="wer",
                   help="Parakeet error used in the GRPO reward (both are logged)")
    p.add_argument("--w_wer", type=float, default=0.0, help="additional Parakeet WER penalty alongside --asr_metric cer")
    p.add_argument("--asr_model", default="moondream/parakeet-ultra")
    p.add_argument("--asr_text_col", default="transcript", help="CSV column with the words the ASR reward scores")
    p.add_argument("--serial_scoring", action="store_true", help="finish scoring each group before the next rollout")
    p.add_argument("--score_workers", type=int, default=1, help="groups scored in parallel; each worker builds its own Parakeet runtime (a custom asr= callable is shared)")
    # prompts and references (Sec 2.5)
    p.add_argument("--hard_frac", type=float, default=0.3, help="share of prompts turned into a hard case (lwr/smr/gsr)")
    p.add_argument("--text_only", action="store_true", help="skip prompts with digits or multi-letter Roman numerals in text, reference or context")
    p.add_argument("--max_tokens", type=int, default=200)
    p.add_argument("--ref_pool", type=int, default=400, help="reference clips (3-10 s)")
    p.add_argument("--ref_pool_per_spk", type=int, default=2)
    p.add_argument("--ref_max_frames", type=int, default=144, help="reference crop in latent frames")
    p.add_argument("--dp_ref_max_frames", type=int, default=None, help="duration predictor's crop (default: --ref_max_frames)")
    p.add_argument("--save_every", type=int, default=250, help="iterations between retained inference checkpoints")
    p.add_argument("--save_state_every", type=int, help="iterations between rolling resume saves (defaults to --save_every)")
    if selected.resume_run:
        folders = [Path(name) for name in sorted(glob.glob(selected.resume_run))
                   if (Path(name) / "train_state.pt").is_file()]
        if len(folders) != 1:
            p.error(f"--resume_run matched {len(folders)} runs with train_state.pt: {folders}")
        folder = folders[0]
        state_path = folder / "train_state.pt"
        state = torch.load(state_path, map_location="cpu", weights_only=True, mmap=True)
        iteration = state["iter"]
        config = state.get("config")
        del state
        if config is None:
            # Older rolling states omit CLI settings. The retained inference checkpoint
            # from the same iteration stores them, including the original KL reference.
            checkpoints = sorted(folder.glob("ckpt_step_*.pt"),
                                 key=lambda path: int(path.stem.split("_")[-1]), reverse=True)
            for path in checkpoints:
                metadata = torch.load(path, map_location="cpu", weights_only=True, mmap=True).get("grpo", {})
                if metadata.get("iter") == iteration:
                    config = metadata.get("config")
                    break
        if not config:
            p.error(f"No saved CLI settings for iteration {iteration} in {folder}; use explicit --resume")
        p.set_defaults(**{**config, "out": str(folder), "resume": str(state_path), "resume_iter": iteration})
    args = p.parse_args(remaining)
    for name in ("ckpt", "config", "data", "ae_checkpoint", "stats_path", "dp_ckpt", "out"):
        if not getattr(args, name):
            p.error(f"missing --{name}")
    if selected.resume_run:
        if args.resume_iter != iteration or args.iters <= iteration:
            p.error(f"Saved iteration is {iteration}; check --resume_iter and --iters")
        if args.w_proxymos and not os.environ.get("PROXYMOS_PYTHON"):
            os.environ["PROXYMOS_PYTHON"] = str(Path(".venv-proxymos/bin/python").absolute())
        if int(os.environ.get("RANK", 0)) == 0:
            print(f"[grpo] {folder}: iterations {iteration + 1}–{args.iters}, burst penalty {args.w_noise_burst}", flush=True)
    if args.w_wer < 0 or (args.w_wer and args.asr_metric != "cer"):
        p.error("--w_wer must be nonnegative and requires --asr_metric cer when enabled")
    if not args.w_noise_burst >= 0:
        p.error("--w_noise_burst must be nonnegative")
    if args.quality_bs < 1:
        p.error("--quality_bs must be positive")
    if args.save_every < 1 or (args.save_state_every is not None and args.save_state_every < 1):
        p.error("checkpoint intervals must be positive")
    if args.rollout_bs is not None and args.rollout_bs < 1:
        p.error("--rollout_bs must be positive")
    if args.resume_iter is not None and not args.resume:
        p.error("--resume_iter requires --resume")
    if int(os.environ.get("WORLD_SIZE", "1")) == 1:
        train_grpo(args)
        return
    if torch.device(args.device).type == "cuda":
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        args.device = f"cuda:{local_rank}"
        if args.score_device and torch.device(args.score_device).type == "cuda":
            args.score_device = args.device
    dist.init_process_group("nccl" if torch.device(args.device).type == "cuda" else "gloo")
    try:
        train_grpo(args)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

import argparse
import sys
import os
import torch

from training.t2l.trainer import set_seed, train

def main():
    parser = argparse.ArgumentParser()
    history = parser.add_mutually_exclusive_group()
    history.add_argument("--text_audio_history", action="store_true",
                         help="Condition on target text plus the preceding fragment's text and audio")
    history.add_argument("--audio_history_only", action="store_true",
                        help="Condition on target text and previous audio only (requires history_frames > 0)")
    parser.add_argument("--finetune", action="store_true",
                        help="Finetune mode: lr=5e-4, SPFM starts after warm-up")
    parser.add_argument("--config", type=str, default="configs/tts.json",
                        help="Path to tts.json config file (default: configs/tts.json)")
    parser.add_argument("--data", type=str, default="generated_audio/combined_dataset_cleaned.csv",
                        help="Path to training metadata CSV")
    parser.add_argument("--out", type=str, default="checkpoints/text2latent",
                        help="Directory for ckpt_step_*.pt and logs (default: checkpoints/text2latent)")
    parser.add_argument("--ae_checkpoint", type=str, default="checkpoints/ae/ae_latest.pt",
                        help="Path to AE checkpoint")
    parser.add_argument("--stats_path", type=str, default="stats_multilingual.pt",
                        help="Path to latent stats .pt file")
    parser.add_argument("--max_steps", type=int, default=1_000_000,
                        help="Maximum optimization steps")
    parser.add_argument("--batch_size", type=int, default=14,
                        help="Training batch size")
    parser.add_argument("--device", type=str, default=None,
                        help="Torch device, e.g. cuda:0 or cpu")
    parser.add_argument("--Ke", type=int, default=None,
                        help="Override batch expansion factor (default: from config)")
    parser.add_argument("--accumulation_steps", type=int, default=1,
                        help="Gradient accumulation steps (default: 1)")
    parser.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="If set and checkpoint_dir has no ckpt_step_*.pt, load this exact .pt file or the latest checkpoint in this directory",
    )
    parser.add_argument(
        "--inference_ref_wav",
        type=str,
        default=None,
        help="WAV for Voice 1 validation inference logs (or set T2L_INFERENCE_REF_WAV).",
    )
    parser.add_argument("--dp_checkpoint", type=str, default="checkpoints/duration_predictor/duration_predictor_final.pt",
                        help="Duration predictor used for the periodic audio samples")
    parser.add_argument("--avg_every", type=int, default=0,
                        help="Multi-GPU without DDP: average the per-GPU copies every N optimizer steps (0 = DDP)")
    parser.add_argument("--batch_seconds", type=float, default=None,
                        help="Length-bucketed batches with this padded-seconds budget per GPU (overrides ttl.train.batch_seconds; 0 = fixed --batch_size)")
    parser.add_argument("--num_workers", type=int, default=4, help="data-loading processes per GPU")
    parser.add_argument("--profile", type=int, default=0, help="time the parts of a training step over N steps (GPU 0) and print averages")
    parser.add_argument("--latents", type=str, default=None,
                        help="katalog z policz_latenty.py: gotowe latenty zamiast liczenia ich enkoderem w każdym kroku")
    parser.add_argument("--wandb", type=str, default=None, help="projekt Weights & Biases (bez tej flagi: bez wandb)")
    parser.add_argument("--wandb_name", type=str, default=None, help="nazwa sesji w wandb")
    parser.add_argument("--peak_tflops", type=float, default=153.0,
                        help="szczytowa wydajność karty do MFU w TFLOPS (domyślnie 153)")
    parser.add_argument("--log_every", type=int, default=10, help="co ile kroków średnie metryki trafiają do wandb")
    parser.add_argument("--val_data", type=str, nargs="+", default=None,
                        help="CSV klipów spoza treningu (bluetts_val.csv, opcjonalnie dalej np. bluetts_val_liczby.csv): "
                             "strata walidacyjna co ttl.train.val_every kroków, osobno dla każdego pliku")
    parser.add_argument("--compile", action="store_true", help="torch.compile(dynamic=True) pola wektorowego")
    parser.add_argument("--profile_kernels", type=int, default=0,
                        help="profiler PyTorcha na N krokach treningu (od 30.), tabela najdroższych kerneli i operacji")
    args = parser.parse_args()

    set_seed(42 + int(os.environ.get("RANK", "0")))  # per rank: else every rank draws the same t / noise
    train(
        finetune=args.finetune,
        audio_history_only=args.audio_history_only,
        text_audio_history=args.text_audio_history,
        config_path=args.config,
        metadata_path=args.data,
        ae_checkpoint=args.ae_checkpoint,
        stats_path=args.stats_path,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        device=args.device or ("cuda:1" if torch.cuda.is_available() else "cpu"),
        Ke=args.Ke,
        accumulation_steps=args.accumulation_steps,
        checkpoint_dir=args.out,
        resume_from=args.resume_from,
        inference_ref_wav=args.inference_ref_wav,
        dp_checkpoint=args.dp_checkpoint,
        avg_every=args.avg_every,
        batch_seconds=args.batch_seconds,
        num_workers=args.num_workers,
        profile=args.profile,
        latents_dir=args.latents,
        wandb_project=args.wandb,
        wandb_name=args.wandb_name,
        peak_tflops=args.peak_tflops,
        log_every=args.log_every,
        compile_vf=args.compile,
        profile_kernels=args.profile_kernels,
        val_data=args.val_data,
    )

if __name__ == "__main__":
    main()

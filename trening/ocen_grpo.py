"""Porównaj checkpointy MikołAI na odłożonych tekstach, używając Parakeet Ultra."""

import argparse
import csv
import os
import re
from pathlib import Path

import pandas as pd
import torch
import torch.distributed as dist

from training.rl.rewards import ParakeetASR, words


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val", required=True)
    parser.add_argument("--text-col")
    parser.add_argument("--model", nargs=2, action="append", required=True, metavar=("LABEL", "CHECKPOINT"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--asr-model", default="moondream/parakeet-ultra")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cfg", type=float, default=1.5)
    args = parser.parse_args()
    from mikolai import MikolAI

    rows = pd.read_csv(args.val, sep=None, engine="python")
    col = args.text_col or next((c for c in ("text", "whisper_phonemes") if c in rows), None)
    if col not in rows:
        parser.error("Podaj --text-col z surowym tekstem referencyjnym.")
    numbers = re.compile(r"\d|\b[IVXLCDM]{2,}\b")
    texts = [(i, text) for i, value in rows[col].dropna().items()
             if (text := str(value).strip()) and words(text) and not numbers.search(text)]
    if not texts:
        parser.error("Po odfiltrowaniu liczb lista tekstów jest pusta.")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    device = torch.device(args.device)
    if world > 1:
        if device.type == "cuda":
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(device)
        dist.init_process_group("gloo")

    local_texts = texts[rank::world]
    print(f"Rank {rank}: {len(local_texts)}/{len(texts)} tekstów, kolumna {col}", flush=True)
    records = []
    try:
        asr = ParakeetASR(args.asr_model, str(device))
        for label, checkpoint in args.model:
            model = MikolAI.from_pretrained(checkpoint, device=str(device))
            for n, (row, text) in enumerate(local_texts, 1):
                audio = model.synteza(text, cfg=args.cfg, kroki=16, ziarno=args.seed)
                wer, cer = asr.score_group_metrics(audio[None], model.sample_rate, text)
                records.append((label, row, text, args.seed, float(cer[0]), float(wer[0])))
                if n % 50 == 0:
                    print(f"Rank {rank} {label}: {n}/{len(local_texts)}", flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if world > 1:
            gathered = [None] * world if rank == 0 else None
            dist.gather_object(records, gathered, dst=0)
            if rank != 0:
                return
            records = [record for shard in gathered for record in shard]
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()

    order = {label: i for i, (label, _) in enumerate(args.model)}
    records.sort(key=lambda record: (order[record[0]], record[1]))
    args.out.mkdir(parents=True, exist_ok=True)
    scores = {label: [] for label, _ in args.model}
    with (args.out / "wyniki.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "row", "text", "seed", "cer", "wer"])
        writer.writerows(records)
        for label, _, _, _, cer, wer in records:
            scores[label].append((cer, wer))

    for label, values in scores.items():
        cer, wer = (sum(metric) / len(values) for metric in zip(*values))
        print(f"{label}: CER {cer:.3%}, WER {wer:.3%}")
    candidate = args.model[-1][0]
    for baseline, _ in args.model[:-1]:
        pairs = list(zip(scores[baseline], scores[candidate]))
        improved = sum(new[0] < old[0] for old, new in pairs)
        worsened = sum(new[0] > old[0] for old, new in pairs)
        print(f"{candidate} vs {baseline}: CER niższy w {improved}, wyższy w {worsened}, "
              f"taki sam w {len(pairs) - improved - worsened}")


if __name__ == "__main__":
    main()

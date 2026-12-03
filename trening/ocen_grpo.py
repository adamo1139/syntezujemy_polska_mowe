"""Porównaj checkpointy MikołAI na odłożonych tekstach, używając Parakeet Ultra."""

import argparse
import csv
import re
from pathlib import Path

import pandas as pd
import torch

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
    print(f"Walidacja: {len(texts)} tekstów, kolumna {col}", flush=True)

    asr = ParakeetASR(args.asr_model, args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    scores = {}
    with (args.out / "wyniki.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "row", "text", "seed", "cer", "wer"])
        for label, checkpoint in args.model:
            model = MikolAI.from_pretrained(checkpoint, device=args.device)
            model_scores = []
            for n, (row, text) in enumerate(texts, 1):
                audio = model.synteza(text, cfg=args.cfg, kroki=16, ziarno=args.seed)
                wer, cer = asr.score_group_metrics(audio[None], model.sample_rate, text)
                model_scores.append((float(cer[0]), float(wer[0])))
                writer.writerow([label, row, text, args.seed, cer[0], wer[0]])
                if n % 50 == 0:
                    file.flush()
                    print(f"{label}: {n}/{len(texts)}", flush=True)
            scores[label] = model_scores
            del model
            if torch.device(args.device).type == "cuda":
                torch.cuda.empty_cache()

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

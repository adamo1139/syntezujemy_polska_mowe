"""Flag source recordings whose GRPO clipped-noise-burst score exceeds the threshold."""
import argparse
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import soundfile as sf
import torch
from tqdm import tqdm

from training.data.audio_utils import codec_pcm16_mono
from training.rl.rewards import clipped_noise_burst


def recordings(manifest):
    seen = set()
    with manifest.open(encoding="utf-8-sig", newline="") as src:
        rows = csv.DictReader(src)
        column = next((k for k in ("filename", "wav_path", "file_id") if k in (rows.fieldnames or [])), None)
        if column is None:
            raise ValueError(f"{manifest}: missing filename column; found {rows.fieldnames}")
        for row in rows:
            name = (row[column] or "").strip()
            if not name:
                raise ValueError(f"{manifest}:{rows.line_num}: empty audio path")
            path = manifest.parent / name
            if path not in seen:
                seen.add(path)
                yield path


@torch.inference_mode()
def score_file(path):
    try:
        frames, sr = sf.read(path, dtype="float32", always_2d=True)
        if not len(frames):
            raise ValueError("empty recording")
        wav = codec_pcm16_mono(torch.from_numpy(frames), sr, 48000)
        if not wav.isfinite().all():
            raise ValueError("nonfinite audio")
        return float(clipped_noise_burst(wav[None], 48000).item()), None
    except (OSError, RuntimeError, ValueError) as exc:
        return None, str(exc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path, help="New TXT file, one absolute audio path per line")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.1)
    args = parser.parse_args()
    if args.workers < 1 or not 0 <= args.threshold <= 1:
        parser.error("workers must be positive and threshold must be in [0, 1]")
    torch.set_num_threads(1)
    paths = recordings(args.manifest.resolve())
    hits = errors = 0
    with args.output.open("x", encoding="utf-8", buffering=1) as out, ThreadPoolExecutor(args.workers) as pool, tqdm(unit="klip") as progress:
        while batch := list(islice(paths, args.workers * 8)):
            for path, (score, error) in zip(batch, pool.map(score_file, batch)):
                if error is not None:
                    errors += 1
                    tqdm.write(f"{path}: {error}", file=sys.stderr)
                elif score > args.threshold:
                    print(path, file=out)
                    hits += 1
            progress.set_postfix(hits=hits, errors=errors, refresh=False)
            progress.update(len(batch))
    print(f"{hits} flagged, {errors} unreadable: {args.output}")
    return int(errors > 0)


if __name__ == "__main__":
    sys.exit(main())

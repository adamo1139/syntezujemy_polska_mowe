"""Flag source recordings whose GRPO clipped-noise-burst score exceeds the threshold."""
import argparse
import csv
import fcntl
import json
import os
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


def save_progress(path, state):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(state, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def scan(args, out):
    manifest = args.manifest.resolve()
    stat = manifest.stat()
    settings = [str(manifest), stat.st_size, stat.st_mtime_ns, args.threshold]
    checkpoint = Path(str(args.output) + ".progress.json")
    out.seek(0, os.SEEK_END)
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text())
        if state["settings"] != settings:
            raise ValueError("Manifest or threshold changed; use a different output file")
        if out.tell() < state["bytes"]:
            raise ValueError("TXT shorter than saved progress; restore the original output file")
        # A cancelled batch may have appended hits before its cursor was committed.
        out.truncate(state["bytes"])
    else:
        if out.tell():
            print("Legacy TXT: preserving known hits; earlier clean clips have no saved cursor.")
        state = dict(settings=settings, done=0, errors=0, bytes=out.tell())
        save_progress(checkpoint, state)
    out.seek(0)
    hits = {line.decode("utf-8").rstrip("\r\n") for line in out}
    paths = recordings(manifest)
    # Rebuild CSV deduplication up to the cursor, without decoding any saved audio.
    for _ in range(state["done"]):
        next(paths)
    with ThreadPoolExecutor(args.workers) as pool, tqdm(initial=state["done"], unit="klip") as progress:
        while batch := list(islice(paths, args.workers * 8)):
            pending = [path for path in batch if str(path) not in hits]
            for path, (score, error) in zip(pending, pool.map(score_file, pending)):
                if error is not None:
                    state["errors"] += 1
                    tqdm.write(f"{path}: {error}", file=sys.stderr)
                elif score > args.threshold:
                    out.write((str(path) + "\n").encode("utf-8"))
                    hits.add(str(path))
            if out.tell() != state["bytes"]:
                out.flush()
                os.fsync(out.fileno())
            state.update(done=state["done"] + len(batch), bytes=out.tell())
            save_progress(checkpoint, state)
            progress.set_postfix(hits=len(hits), errors=state["errors"], refresh=False)
            progress.update(len(batch))
    print(f"{len(hits)} flagged, {state['errors']} unreadable: {args.output}")
    return int(state["errors"] > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path, help="New TXT file, one absolute audio path per line")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--resume", action="store_true", help="Continue this scan or import hits from a legacy TXT")
    args = parser.parse_args()
    if args.workers < 1 or not 0 <= args.threshold <= 1:
        parser.error("workers must be positive and threshold must be in [0, 1]")
    torch.set_num_threads(1)
    if not args.output.exists() and Path(str(args.output) + ".progress.json").exists():
        parser.error("Saved progress exists but the associated TXT is missing")
    with args.output.open("a+b" if args.resume else "x+b") as out:
        try:
            fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another scan is writing this TXT")
        return scan(args, out)


if __name__ == "__main__":
    sys.exit(main())

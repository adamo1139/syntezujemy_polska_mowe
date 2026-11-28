import torch
from torch.utils.data import Dataset
import soundfile as sf
import pandas as pd
import os
import json
import numpy as np
import torchaudio
import torch.nn.functional as F
import string

# Ensure these local modules exist in your project structure
from training.data.text_vocab import text_to_indices, VOCAB_LIST, normalize_text, wrap_lang_tags
from training.data.audio_utils import ensure_sr

# espeak language codes for non-Hebrew languages
_ESPEAK_LANG = {
    "en": "en-us",
    "es": "es",
}

# Rozszerzenia, których nie uzupełniamy o '.wav' (oryginał znał tylko .wav i .mp3; nasze klipy to FLAC).
_AUDIO_EXTS = ('.wav', '.flac', '.mp3', '.ogg')


class Text2LatentDataset(Dataset):
    """
    Dataset for text-to-latent training based on TTS/WildSpoof.
    
    Paper alignment:
    - Returns full utterances (cropping happens in training loop/collate).
    - Prioritizes Self-Reference (ref_wav = target_wav) to match the
      "randomly cropping input audio" strategy.
    - Text is pre-processed (normalized and phonemized) in __init__ 
      to prevent DataLoader bottlenecks during training.
    """

    def __init__(
        self,
        metadata_path: str,
        sample_rate: int = 44100,
        hop_length: int = 512,
        max_wav_len: int | None = None,      # e.g., 44100 * 20
        max_text_len: int | None = None,
        default_lang: str = "he",         # Fallback language if CSV has no 'lang' column
        affricate_ligatures: bool = False,  # fold t͡s/tʃ/dʒ/dz into ʦ/ʧ/ʤ/ʣ (config key)
        lang_tags: bool = False,          # '<lang>' + ids + '</lang>' (config key)
        load_ref: bool = True,            # False: bez drugiego klipu jako wzorca (zwracany jest ten sam klip)
        latents_dir: str | None = None,   # katalog z policz_latenty.py: zwracane są latenty [144, T] zamiast audio
        context_chars: int = 0,
        history_frames: int = 0,
        latent_hop: int = 3072,
        audio_history_only: bool = False,
    ):
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.max_wav_len = max_wav_len
        self.max_text_len = max_text_len
        self.default_lang = default_lang
        self.lang_tags = lang_tags
        # The voice reference is independent of the acoustic continuation input.
        self.load_ref = load_ref and not context_chars
        self.audio_history_only = audio_history_only
        self.history_frames = history_frames
        self.latent_hop = latent_hop
        self.context_chars = context_chars
        self.latents_dir = latents_dir
        self._lat_mm = None
        if latents_dir:
            with open(os.path.join(latents_dir, "indeks.json"), encoding="utf-8") as f:
                self.lat_meta = json.load(f)
            self.lat_index = self.lat_meta["klipy"]

        # --- 1. Load Metadata ---
        if not os.path.exists(metadata_path):
             raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

        # Auto-detect separator
        self.df = pd.read_csv(metadata_path, sep=None, engine='python')

        # Initial filtering (loose)
        if 'wer_score' in self.df.columns:
            self.df = self.df[self.df['wer_score'] <= 0.0]
        
        # Normalize columns
        rename_map = {
            'filename': 'wav_path',
            'whisper_phonemes': 'text', 
            'file_id': 'wav_path', 
        }
        self.df.rename(columns=rename_map, inplace=True)

        # Fallback for headerless pipe-separated files
        if 'wav_path' not in self.df.columns or 'text' not in self.df.columns:
             try:
                 self.df = pd.read_csv(
                    metadata_path,
                    sep='|',
                    header=None, 
                    usecols=[0, 1],
                    names=['wav_path', 'text'], 
                    dtype={'wav_path': str, 'text': str}
                )
             except Exception:
                 pass

        self.root_dir = os.path.dirname(metadata_path)
        self.wavs_dir = self._detect_wav_dir(self.root_dir, self.df)

        # Drop empty text
        self.df = self.df.dropna(subset=['text'])

        # Optional intervals in a continuous source recording, at its native sample rate.
        self.segmented = bool({"start_frame", "end_frame"} & set(self.df.columns))
        if self.segmented:
            if not {"start_frame", "end_frame"} <= set(self.df.columns):
                raise ValueError("Provide both start_frame and end_frame")
            if latents_dir:
                raise ValueError("Cached clip latents require distinct target files; use raw audio for source intervals")
            self._index_intervals()

        if history_frames and not self.segmented:
            # Original context manifests predate previous_audio. Their cache names identify both the
            # original recording (digest) and the contiguous split number within that recording.
            if "previous_audio" not in self.df:
                parts = self.df.wav_path.str.extract(r"^(.*_klipy/[0-9a-f]{2}/[0-9a-f]{64})_(\d+)\.flac$")
                number = pd.to_numeric(parts[1])
                self.df["previous_audio"] = (parts[0] + "_" + (number - 1).astype("Int64").astype(str)
                                             + ".flac").where(number > 0)
            # Both halves must belong to this split and speaker. Never pair independent clips by CSV order.
            targets = pd.MultiIndex.from_frame(self.df[["wav_path", "speaker_id"]])
            previous = pd.MultiIndex.from_frame(self.df[["previous_audio", "speaker_id"]])
            self.df["previous_audio"] = self.df.previous_audio.where(previous.isin(targets))

        # --- 2. Language setup ---
        if 'lang' not in self.df.columns:
            self.df['lang'] = self.default_lang
        else:
            self.df['lang'] = self.df['lang'].fillna(self.default_lang)

        # --- 2b. Batch Pre-processing (Normalization & Phonemization) ---
        # Hebrew: normalize text upfront
        he_mask = self.df["lang"] == "he"
        if he_mask.any():
            self.df.loc[he_mask, "text"] = self.df[he_mask].apply(
                lambda row: normalize_text(row["text"], apply_hebrew_fixes=True, affricate_ligatures=affricate_ligatures), axis=1
            )

        # Non-Hebrew: phonemize only rows not already pre-computed by combine_datasets.py
        non_he_mask = self.df["lang"] != "he"
        if "phonemized" in self.df.columns:
            needs_phonemization = non_he_mask & ~self.df["phonemized"].fillna(False).astype(bool)
        else:
            needs_phonemization = non_he_mask

        if needs_phonemization.any():
            # Normalize raw text before phonemization to clean up emojis, punctuation, etc.
            self.df.loc[needs_phonemization, "text"] = self.df[needs_phonemization].apply(
                lambda row: normalize_text(row["text"], apply_hebrew_fixes=False, affricate_ligatures=affricate_ligatures), axis=1
            )
            self._phonemize_with_espeak(needs_phonemization)
            # Re-normalize to catch any post-phonemization spacing issues
            self.df.loc[needs_phonemization, "text"] = self.df[needs_phonemization].apply(
                lambda row: normalize_text(row["text"], apply_hebrew_fixes=False, affricate_ligatures=affricate_ligatures), axis=1
            )
        elif non_he_mask.any():
            print(f"[Dataset] Skipping espeak — {non_he_mask.sum()} non-Hebrew rows already phonemized.")
            # Still apply normalization to already phonemized text
            self.df.loc[non_he_mask, "text"] = self.df[non_he_mask].apply(
                lambda row: normalize_text(row["text"], apply_hebrew_fixes=False, affricate_ligatures=affricate_ligatures), axis=1
            )

        # Check vocab coverage for Hebrew only
        all_he_text = "".join(self.df.loc[he_mask, "text"].astype(str).tolist())
        missing = set(all_he_text) - set(VOCAB_LIST)
        if missing:
            print(f"[Dataset] Warning: Missing chars in VOCAB: {repr(''.join(sorted(missing)))}")

        # Strict Filter for Hebrew only
        def has_unknown(row) -> bool:
            ids = text_to_indices(str(row["text"]), lang=str(row["lang"]))
            return any(i == 0 for i in ids)

        he_rows = self.df[he_mask]
        if not he_rows.empty:
            bad_he = he_rows.apply(has_unknown, axis=1)
            if bad_he.sum() > 0:
                print(f"[Dataset] Dropping {bad_he.sum()} Hebrew samples with unknown tokens.")
                self.df = self.df.drop(he_rows[bad_he].index).reset_index(drop=True)

        # --- 3. Length Filtering ---
        if self.max_text_len is not None:
            mask = self.df['text'].astype(str).str.len() <= self.max_text_len
            self.df = self.df[mask].reset_index(drop=True)

        if self.latents_dir:
            # długości z indeksu latentów zamiast odczytu nagłówków plików; klipy spoza indeksu są pomijane
            klucze = self.df['wav_path'].map(lambda w: self._resolve_path(w))
            w_indeksie = klucze.isin(set(self.lat_index))
            if (~w_indeksie).any():
                print(f"[Dataset] {int((~w_indeksie).sum())} klipów nie ma w {latents_dir}/indeks.json — pomijam")
            self.df = self.df[w_indeksie].reset_index(drop=True)
            if self.history_frames:
                previous = self.df.previous_audio.map(self._resolve_path, na_action="ignore")
                self.df["previous_audio"] = self.df.previous_audio.where(previous.isin(self.lat_index))
            self.df['dur_sec'] = self.df['wav_path'].map(lambda w: float(self.lat_index[self._resolve_path(w)][2]))
            if self.max_wav_len is not None:
                self.df = self.df[self.df['dur_sec'] * self.sample_rate <= self.max_wav_len].reset_index(drop=True)
        elif self.max_wav_len is not None:
            print(f"[Dataset] Filtering audio > {self.max_wav_len} samples...")
            durs = self.df["dur_sec"] if self.segmented else self.df.apply(self._duration_sec, axis=1)
            self.df['dur_sec'] = durs   # do kubełków po długości (BucketBatchSampler)
            mask_wav = durs * self.sample_rate <= self.max_wav_len
            self.df = self.df[mask_wav].reset_index(drop=True)

        # --- 4. Speaker ID & Strict WER Filter ---
        self._assign_speaker_ids()
        
        if 'wer_score' in self.df.columns:
            # Strict WER Filter: Only allow samples with wer_score <= 0.0 for ALL speakers
            len_before = len(self.df)
            self.df = self.df[self.df['wer_score'] <= 0.0].reset_index(drop=True)
            print(f"[Dataset] WER Filter dropped {len_before - len(self.df)} samples.")

        # --- 5. Indexing ---
        # Map speaker_id -> indices for same-speaker references.
        self.speaker_to_indices = {k: v for k, v in self.df.groupby('speaker_id').indices.items()}
        print(f"[Dataset] Loaded {len(self.df)} samples across {len(self.speaker_to_indices)} speakers.")

    def _phonemize_with_espeak(self, mask):
        """Batch-phonemize non-Hebrew rows using espeak-ng via the phonemizer library."""
        try:
            from phonemizer.backend import EspeakBackend
            from phonemizer.separator import Separator
        except ImportError:
            raise ImportError(
                "phonemizer is required for non-Hebrew TTS data. "
                "Install it with: pip install phonemizer"
            )

        sep = Separator(phone='', word=' ', syllable='')

        for lang_code in self.df.loc[mask, 'lang'].unique():
            lang_mask = mask & (self.df['lang'] == lang_code)
            espeak_lang = str(_ESPEAK_LANG.get(lang_code, lang_code))
            texts = self.df.loc[lang_mask, 'text'].tolist()

            print(f"[Dataset] Batch phonemizing {len(texts)} '{lang_code}' samples with espeak ({espeak_lang})...")
            backend = EspeakBackend(
                espeak_lang,
                preserve_punctuation=True,
                with_stress=True,
                language_switch='remove-flags',
            )
            ipa_texts = backend.phonemize(
                texts, 
                separator=sep, 
                njobs=os.cpu_count() or 1,
            )
            self.df.loc[lang_mask, 'text'] = ipa_texts

    @property
    def speaker_ids(self):
        return self.df['speaker_id'].values

    def __len__(self):
        return len(self.df)

    def _detect_wav_dir(self, root, df):
        # Heuristic to find where wavs are stored
        if len(df) == 0: return root
        
        first_wav = str(df.iloc[0]['wav_path']).strip()
        if not first_wav.lower().endswith(_AUDIO_EXTS): first_wav += '.wav'
        
        # Check explicit 'wavs' subdir
        explicit_wavs = os.path.join(root, 'wavs')
        if os.path.exists(os.path.join(explicit_wavs, first_wav)):
            return explicit_wavs
            
        # Check root
        if os.path.exists(os.path.join(root, first_wav)):
            return root
            
        # Check first-level subdirectories
        if os.path.exists(root):
            for d in os.listdir(root):
                sub = os.path.join(root, d)
                if os.path.isdir(sub) and os.path.exists(os.path.join(sub, first_wav)):
                    return sub
        return root

    def _resolve_path(self, wav_name):
        wav_name = str(wav_name).strip()
        if not wav_name.lower().endswith(_AUDIO_EXTS):
            wav_name += '.wav'
        if os.path.isabs(wav_name):
            return wav_name
        return os.path.join(self.wavs_dir, wav_name)

    def _index_intervals(self):
        for name in ("start_frame", "end_frame"):
            values = pd.to_numeric(self.df[name], errors="raise")
            if values.isna().any() or (values % 1 != 0).any():
                raise ValueError(f"{name} must contain integer sample offsets")
            self.df[name] = values.astype("int64")
        if (self.df.start_frame < 0).any() or (self.df.end_frame <= self.df.start_frame).any():
            raise ValueError("Invalid audio interval")
        self.df = self.df.copy()
        durations = {}
        for wav, group in self.df.groupby("wav_path"):
            info = sf.info(self._resolve_path(wav))
            if group.end_frame.max() > info.frames:
                raise ValueError(f"Interval extends beyond {wav}")
            durations[wav] = info.samplerate
        self.df["dur_sec"] = (self.df.end_frame - self.df.start_frame) / self.df.wav_path.map(durations)
        if self.context_chars:
            ordered = self.df.sort_values(["wav_path", "start_frame"])
            for name, shift, edge, other in (("left_context", 1, "start_frame", "end_frame"),
                                             ("right_context", -1, "end_frame", "start_frame")):
                neighbor = ordered.shift(shift)
                adjacent = ((ordered.wav_path == neighbor.wav_path) & (ordered.speaker_id == neighbor.speaker_id)
                            & (ordered[edge] == neighbor[other]))
                self.df[name] = neighbor.text.where(adjacent, "")
                if self.history_frames and shift == 1:
                    self.df["previous_audio"] = neighbor.wav_path.where(adjacent)
                    self.df["previous_start"] = neighbor.start_frame.where(adjacent)

    def _duration_sec(self, row):
        """Długość klipu w sekundach z nagłówka pliku; 0.0, gdy pliku nie da się odczytać (jak _is_duration_ok: zostaje)."""
        try:
            info = sf.info(self._resolve_path(row['wav_path']))
            return info.frames / info.samplerate if info.samplerate else 0.0
        except Exception:
            return 0.0

    def durations(self) -> list[float]:
        """Długości wszystkich klipów w sekundach (liczone przy filtrowaniu, inaczej teraz)."""
        if 'dur_sec' not in self.df.columns:
            self.df['dur_sec'] = self.df.apply(self._duration_sec, axis=1)
        return self.df['dur_sec'].astype(float).tolist()

    def _is_duration_ok(self, row):
        try:
            wav_path = self._resolve_path(row['wav_path'])
            info = sf.info(wav_path)
            if info.samplerate == 0: return False
            est_samples = (info.frames / info.samplerate) * self.sample_rate
            return est_samples <= self.max_wav_len
        except:
            return True

    def _assign_speaker_ids(self):
        self.df['speaker_id'] = self.df['speaker_id'].astype(int)

    def _load_latent(self, path, tail=None):
        """Latenty klipu [144, T] (float32, nieznormalizowane) z pliku policz_latenty.py."""
        if self._lat_mm is None:   # otwierane leniwie, osobno w każdym procesie wczytującym
            self._lat_mm = np.load(os.path.join(self.latents_dir, "latenty.npy"), mmap_mode="r")
        off, n, _ = self.lat_index[path]
        if tail is not None:
            off, n = off + max(0, n - tail), min(n, tail)
        return torch.from_numpy(np.asarray(self._lat_mm[off:off + n], dtype=np.float32).T.copy())

    def _load_wav_by_index(self, idx):
        if self.latents_dir:
            return self._load_latent(self._resolve_path(self.df.iloc[idx]["wav_path"]))
        row = self.df.iloc[idx]
        wav_path = self._resolve_path(row['wav_path'])

        if not os.path.exists(wav_path):
            raise FileNotFoundError(f"File not found: {wav_path}")

        interval = dict(start=int(row.start_frame), stop=int(row.end_frame)) if self.segmented else {}
        wav_numpy, sr = sf.read(wav_path, dtype='float32', **interval)
        wav = torch.from_numpy(wav_numpy).float()
        
        # Stereo to Mono
        if wav.dim() > 1: 
            wav = wav.mean(dim=1)
        
        # Resample
        wav = ensure_sr(wav, sr, self.sample_rate, device='cpu')
        
        # Ensure [T] shape
        if wav.dim() != 1:
            if wav.dim() == 2: wav = wav.mean(dim=0)
            else: raise RuntimeError(f"Bad shape {wav.shape} for {wav_path}")

        # Safety: NaN/Inf
        if not torch.isfinite(wav).all():
            wav = torch.nan_to_num(wav)

        # Pad to at least one hop_length (prevents issues in latent encoding)
        if wav.numel() < self.hop_length:
            wav = F.pad(wav, (0, self.hop_length - wav.numel()))
        return wav

    def _history(self, row, wav):
        path = row["previous_audio"]
        width = self.history_frames
        if pd.isna(path):
            history = wav[..., :0]
        elif self.latents_dir:
            history = self._load_latent(self._resolve_path(path), tail=width)
        else:
            with sf.SoundFile(self._resolve_path(path)) as src:
                start, end = (int(row.previous_start), int(row.start_frame)) if self.segmented else (0, len(src))
                count = min(end - start, int(np.ceil(width * self.latent_hop * src.samplerate / self.sample_rate)))
                src.seek(end - count)
                samples = src.read(count, dtype="float32", always_2d=True).mean(axis=1)
                history = ensure_sr(torch.from_numpy(samples), src.samplerate, self.sample_rate, device="cpu").reshape(-1)
        if not self.latents_dir:
            width *= self.latent_hop
        history = history[..., -width:]
        return F.pad(history, (width - history.size(-1), 0)), history.size(-1)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # Text is already fully phonemized and normalized from __init__
        text = str(row['text']).strip()
        speaker_id = int(row['speaker_id'])
        lang = str(row.get('lang', self.default_lang))

        # 1. Load Target Wav
        wav = self._load_wav_by_index(idx)
        
        # 2. Reference Audio Strategy (Zero-Shot Training)
        same_speaker_indices = self.speaker_to_indices.get(speaker_id, [])
        # Cross-utterance reference: pick a different utterance from same speaker
        use_cross_ref = self.load_ref and len(same_speaker_indices) > 1
        
        if use_cross_ref:
            # O(1) rejection sampling — avoids building an O(N) exclusion list
            ref_idx = idx
            for _ in range(10):
                candidate_idx = np.random.choice(same_speaker_indices)
                if candidate_idx != idx:
                    ref_idx = candidate_idx
                    break

            if ref_idx != idx:
                ref_wav = self._load_wav_by_index(ref_idx)
                is_self_ref = False
            else:
                # Statistically only hits with 1-2 utterances per speaker
                ref_wav = wav.clone()
                is_self_ref = True
        else:
            # Self-reference: clone target (cropping happens in training loop)
            ref_wav = wav.clone()
            is_self_ref = True
        
        ref_speaker_id = speaker_id

        # 3. Text to Indices
        ids = text_to_indices(text, lang=lang)
        if self.lang_tags:
            ids = wrap_lang_tags(ids, lang)
        text_ids = torch.tensor(ids, dtype=torch.long)
        
        item = wav, text_ids, speaker_id, ref_wav, is_self_ref, ref_speaker_id
        if self.audio_history_only:
            return (*item, None, self._history(row, wav))
        if self.context_chars:
            def neighbor(column):
                value = row.get(column)
                return text_to_indices(normalize_text(value), lang=lang) if pd.notna(value) else []
            left = neighbor("left_context")[-self.context_chars:]
            right = neighbor("right_context")[:self.context_chars]
            item = (*item, (text_ids.new_tensor(left), text_ids, text_ids.new_tensor(right)))
            if self.history_frames:
                return (*item, self._history(row, wav))
            return item
        return item


def collate_text2latent(batch):
    """
    Collate function to pad batches.
    Returns:
       wavs_padded:     [B, 1, T]
       texts_padded:    [B, T_txt]
       text_masks:      [B, 1, T_txt]
       wav_lengths:     [B]
       speaker_ids:     [B]
       ref_wavs_padded: [B, 1, T_ref]
       ref_lengths:     [B]
       is_self_ref:     [B] (bool)
       ref_speaker_ids: [B]
    """
    # Unpack
    context = ()
    histories = ()
    if len(batch[0]) == 8:
        tails, lengths = zip(*(item[-1] for item in batch))
        histories = ((torch.stack(tails), torch.tensor(lengths)),)
        batch = [item[:-1] for item in batch]
    if len(batch[0]) == 7:
        from training.t2l.models.text_encoder import pack_context
        window = pack_context([item[-1] for item in batch]) if batch[0][-1] is not None else None
        context = (window,)
        batch = [item[:-1] for item in batch]
    wavs, texts, spk_ids, ref_wavs, is_self, ref_spk_ids = zip(*batch)

    # 1. Pad Target Wavs
    # audio [T] albo (z latents_dir) latenty [C, T]; długości w próbkach albo w klatkach
    max_wav = max(w.shape[-1] for w in wavs)
    wavs_padded = []
    wav_lens = []
    for w in wavs:
        pad = max_wav - w.shape[-1]
        wavs_padded.append(F.pad(w, (0, pad)))
        wav_lens.append(w.shape[-1])
    
    wavs_padded = torch.stack(wavs_padded)
    if wavs_padded.dim() == 2:
        wavs_padded = wavs_padded.unsqueeze(1) # [B, 1, T]
    wav_lens = torch.tensor(wav_lens, dtype=torch.long)

    # 2. Pad Reference Wavs
    max_ref = max(w.shape[-1] for w in ref_wavs)
    ref_padded = []
    ref_lens = []
    for w in ref_wavs:
        pad = max_ref - w.shape[-1]
        ref_padded.append(F.pad(w, (0, pad)))
        ref_lens.append(w.shape[-1])
        
    ref_padded = torch.stack(ref_padded)
    if ref_padded.dim() == 2:
        ref_padded = ref_padded.unsqueeze(1) # [B, 1, T_ref]
    ref_lens = torch.tensor(ref_lens, dtype=torch.long)
    
    # 3. Pad Text
    max_txt = max(t.shape[0] for t in texts)
    txt_padded = []
    txt_masks = []
    for t in texts:
        pad = max_txt - t.shape[0]
        txt_padded.append(F.pad(t, (0, pad), value=0)) # 0 is usually padding ID
        
        mask = torch.zeros(max_txt, dtype=torch.float32)
        mask[:t.shape[0]] = 1.0
        txt_masks.append(mask)
        
    txt_padded = torch.stack(txt_padded)          # [B, T_txt]
    txt_masks = torch.stack(txt_masks).unsqueeze(1) # [B, 1, T_txt]
    
    # 4. Metadata
    spk_ids = torch.tensor(spk_ids, dtype=torch.long)
    is_self = torch.tensor(is_self, dtype=torch.bool)
    ref_spk_ids = torch.tensor(ref_spk_ids, dtype=torch.long)

    return wavs_padded, txt_padded, txt_masks, wav_lens, spk_ids, ref_padded, ref_lens, is_self, ref_spk_ids, *context, *histories
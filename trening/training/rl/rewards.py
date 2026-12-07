"""Rewards for FlowTTS-GRPO (arXiv 2606.23190, Sec 2.3): speaker similarity, ASR error rate and DNSMOS.

Reward models are imported when built: `pip install speechbrain speechmos onnxruntime-gpu==1.23.2 kestrel==0.9.1`.
The ASR reward is any callable `asr(wav, sr, text, lang) -> error rate in [0, 1]`.
"""

import os
from contextlib import nullcontext
import re
import unicodedata
from importlib.resources import files
from types import SimpleNamespace

import numpy as np
import torch
import torchaudio


def _to_16k(wav, sr, kaiser=False):
    """kaiser: the training resampler (sinc, Kaiser window, width 64), used for the speaker and DNSMOS rewards."""
    w = torch.as_tensor(wav, dtype=torch.float32)
    if w.dim() == 1:
        w = w[None]
    if sr == 16000:
        return w
    if kaiser:
        return torchaudio.functional.resample(w, sr, 16000, lowpass_filter_width=64, rolloff=0.9475937167399596,
                                              resampling_method="sinc_interp_kaiser", beta=14.769656459379492)
    return torchaudio.functional.resample(w, sr, 16000)


try:
    from rapidfuzz.distance.Levenshtein import distance as _native_edit_distance
except ImportError:
    _native_edit_distance = None


def error_rate(ref, hyp):
    """Levenshtein distance between two token lists over the reference length, capped at 1 (WER on words)."""
    if _native_edit_distance is not None:
        return min(1.0, _native_edit_distance(ref, hyp) / max(1, len(ref)))
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return min(1.0, d[-1] / max(1, len(ref)))


def words(text):
    """Case-insensitive WER tokens, retaining Polish letters in canonical Unicode form."""
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text.casefold()))


class SpeakerSim:
    """Cosine of ECAPA speaker embeddings at 16 kHz (the paper uses ERes2Net, a model of the same kind)."""

    def __init__(self, device="cpu"):
        tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        from speechbrain.inference.speaker import EncoderClassifier
        # speechbrain turns TF32 on at import; the trainer's numerics stay as they were
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
        self.device = device
        self.model = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                                    run_opts={"device": device})

    @torch.no_grad()
    def embed(self, wav, sr):
        """[T] or [B, T] audio -> [B, 192] unit-norm embeddings."""
        w = _to_16k(torch.as_tensor(wav, device=self.device), sr, kaiser=True)
        e = self.model.encode_batch(w.to(self.device)).reshape(w.shape[0], -1)
        return torch.nn.functional.normalize(e, dim=-1)

    @staticmethod
    def reference_target(embeddings):
        """Centroid, lower quartile and population std of leave-one-out cosine agreement."""
        if len(embeddings) < 4:
            raise ValueError("Similarity calibration requires at least four reference clips per speaker")
        vectors = torch.stack(embeddings).float()
        total = vectors.sum(dim=0)
        others = torch.nn.functional.normalize(total - vectors, dim=-1)
        agreement = (vectors * others).sum(dim=-1)
        return torch.nn.functional.normalize(total, dim=0), torch.quantile(agreement, 0.25).item(), agreement.std(unbiased=False).item()

    def __call__(self, wavs, sr, ref_emb, ceiling=None):
        """Cosine of each of `wavs` ([T] or [B, T]) to the unit-norm reference embedding. Returns [B]."""
        ref_emb = ref_emb.to(self.device)
        scores = self.embed(wavs, sr) @ ref_emb
        if ceiling is not None:
            scores = scores.clamp(max=ceiling)
        return scores.float().cpu().numpy()


@torch.no_grad()
def clipped_noise_burst_frames(wavs, sr):
    """Coincident clipping and transient high-frequency energy per 5 ms frame."""
    if sr != 48000:
        raise ValueError("Clipped noise burst calibration requires 48 kHz audio")
    frame, hop = 960, 240  # 20 ms frames, every 5 ms
    x = torch.nn.functional.pad(wavs.float(), (frame // 2, frame // 2))
    frames = x.unfold(-1, frame, hop)
    clipped = (frames.abs() >= 32767 / 32768).float().mean(-1)
    window = torch.hann_window(frame, device=x.device)
    spectrum = torch.fft.rfft(frames.clamp(-1, 1) * window)
    power = spectrum[..., 320:].abs().square().sum(-1) / window.sum().square()
    db = 10 * power.clamp_min(1e-14).log10()
    # Median over +/- 250 ms retains the local background around a brief burst.
    background = torch.nn.functional.pad(db, (50, 50), mode="replicate").unfold(-1, 101, 1).median(-1).values
    level = ((db + 35) / 15).clamp(0, 1)
    rise = ((db - background - 12) / 18).clamp(0, 1)
    clipping = ((clipped - 0.01) / 0.14).clamp(0, 1)
    return level * rise * clipping


def clipped_noise_burst(wavs, sr):
    """Worst coincident clipping and transient 16–24 kHz energy, in [0, 1] per clip."""
    return clipped_noise_burst_frames(wavs, sr).amax(-1)


class DNSMOS:
    """P.835 OVRL from the speechmos model, on the local scoring device."""

    def __init__(self, device="cpu"):
        import onnxruntime as ort

        self.device = torch.device(device)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        if self.device.type == "cuda":
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("DNSMOS on CUDA requires onnxruntime-gpu and its CUDAExecutionProvider")
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            self.stream = torch.cuda.Stream(device=self.device)
            options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            providers = [("CUDAExecutionProvider", {
                "device_id": self.device.index, "user_compute_stream": str(self.stream.cuda_stream),
                "cudnn_conv_algo_search": "HEURISTIC", "use_tf32": 0,
            })]
        path = files("speechmos").joinpath("dnsmos_models", "sig_bak_ovr.onnx")
        self.session = ort.InferenceSession(str(path), options, providers=providers)
        if self.device.type == "cuda" and self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError(f"DNSMOS failed to initialize CUDA on {self.device}")
        self.session.disable_fallback()
        print(f"[grpo] DNSMOS OVRL: {self.session.get_providers()[0]} on {self.device}", flush=True)

    @torch.inference_mode()
    def score_group(self, wavs, sr):
        with torch.cuda.stream(self.stream) if self.device.type == "cuda" else nullcontext():
            audio = torch.as_tensor(wavs, dtype=torch.float32, device=self.device)
            if audio.ndim != 2 or not audio.size(-1):
                raise ValueError("DNSMOS expects a batch of non-empty mono waveforms")
            audio = _to_16k(audio, sr, kaiser=True)
            audio = audio / audio.abs().amax(dim=-1, keepdim=True).clamp_min(1)
            # Match speechmos: double short recordings until they span a 9.01 s window.
            while audio.size(-1) < 144160:
                audio = audio.repeat(1, 2)
            windows = audio.unfold(-1, 144160, 16000)
            # speechmos truncates the duration to whole seconds before counting hops.
            windows = windows[:, :max(1, audio.size(-1) // 16000 - 9)]
            raw = []
            for group in windows.unbind(1):
                group = group.contiguous()
                output = torch.empty((len(group), 3), dtype=torch.float32, device=self.device)
                binding = self.session.io_binding()
                dev, idx = self.device.type, self.device.index or 0
                binding.bind_input("input_1", dev, idx, np.float32, group.shape, group.data_ptr())
                binding.bind_output("Identity:0", dev, idx, np.float32, output.shape, output.data_ptr())
                self.session.run_with_iobinding(binding)
                raw.append(output[:, 2])
            ovrl = torch.stack(raw)
            return ((-0.06766283 * ovrl + 1.11546468) * ovrl + 0.04602535).mean(0).cpu().numpy()

    def __call__(self, wav, sr):
        return float(self.score_group(wav[None], sr)[0])


class DistillMOS:
    def __init__(self, device):
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Distill-MOS reward requires a CUDA scoring device")
        from distillmos import ConvTransformerSQAModel

        self.model = ConvTransformerSQAModel().eval().requires_grad_(False).to(self.device)

    @torch.no_grad()
    def score_group(self, wavs, sr):
        audio = torch.as_tensor(wavs, dtype=torch.float32, device=self.device)
        audio = _to_16k(audio, sr).clamp(-1, 1)
        return self.model(audio).reshape(-1).cpu().numpy()


class SheetMOS:
    MODEL_ID = "bvcc/sslmos-wavlm_large/1337"

    def __init__(self, device):
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("SHEET MOS reward requires a CUDA scoring device")

        import yaml
        from huggingface_hub import hf_hub_download
        from sheet.models.sslmos import SSLMOS

        def download(filename):
            return hf_hub_download("unilight/sheet-models", f"{self.MODEL_ID}/{filename}")

        with open(download("config.yml"), encoding="utf-8") as file:
            config = yaml.safe_load(file)
        self.model = self._build_model(SSLMOS, config)
        weights = torch.load(download("checkpoint-best.bin"), map_location="cpu", mmap=True, weights_only=True)
        self.model.load_state_dict(weights)
        self.model.eval().requires_grad_(False).to(self.device)

    @staticmethod
    def _build_model(model_type, config):
        import sys
        from types import ModuleType

        from s3prl.upstream.wavlm.hubconf import wavlm_large

        # The full S3PRL registry imports unrelated backends that require removed
        # torchaudio APIs. Register only the upstream used by this checkpoint.
        name = "s3prl.hub"
        if name in sys.modules:
            return model_type(config["model_input"], **config["model_params"])
        registry = ModuleType(name)
        registry.wavlm_large = wavlm_large
        registry.options = lambda only_registered_ckpt=False: ["wavlm_large"]
        sys.modules[name] = registry
        try:
            return model_type(config["model_input"], **config["model_params"])
        finally:
            sys.modules.pop(name, None)

    @torch.no_grad()
    def score_group(self, wavs, sr):
        audio = torch.as_tensor(wavs, dtype=torch.float32, device=self.device)
        audio = _to_16k(audio, sr).clamp(-1, 1)
        if audio.shape[-1] < 1040:
            audio = torch.nn.functional.pad(audio, (0, 1040 - audio.shape[-1]))
        lengths = torch.full((len(audio),), audio.shape[-1], dtype=torch.long, device=self.device)
        inputs = {"waveform": audio, "waveform_lengths": lengths}
        return self.model.mean_net_inference(inputs)["scores"].cpu().numpy()


class ProxyMOS:
    def __init__(self, device):
        import atexit
        import subprocess
        from pathlib import Path
        from threading import Lock

        from huggingface_hub import hf_hub_download

        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("ProxyMOS requires CUDA.")
        python = os.environ.get("PROXYMOS_PYTHON")
        if not python or not Path(python).is_file():
            raise ValueError("Set PROXYMOS_PYTHON to the isolated fairseq2 environment's Python.")
        checkpoint = os.environ.get("PROXYMOS_CHECKPOINT") or hf_hub_download(
            "lab260/ProxyMos", "best_model_full.pt"
        )
        self.lock = Lock()
        env = os.environ.copy()
        lib = str(Path(python).absolute().parent.parent / "lib")
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            path for path in (lib, env.get("LD_LIBRARY_PATH")) if path
        )
        self.process = subprocess.Popen(
            [python, str(Path(__file__).with_name("proxymos_worker.py")), str(device), checkpoint],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env,
        )
        atexit.register(self._close)
        self._receive()

    def _close(self):
        import subprocess

        self.process.stdin.close()
        self.process.stdout.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def _receive(self):
        import pickle

        try:
            ok, result = pickle.load(self.process.stdout)
        except EOFError as exc:
            raise RuntimeError("ProxyMOS worker exited. See its stderr.") from exc
        if not ok:
            raise RuntimeError(f"ProxyMOS worker failed:\n{result}")
        return result

    def score_group(self, wavs, sr):
        import pickle

        with self.lock:
            pickle.dump((np.asarray(wavs, dtype=np.float32), sr), self.process.stdin)
            self.process.stdin.flush()
            return self._receive()


class UTMOS22:
    def __init__(self, device):
        from training.utmos import wczytaj_utmos

        self.device = torch.device(device)
        self.model = wczytaj_utmos(self.device)

    @torch.no_grad()
    def score_group(self, wavs, sr):
        audio = torch.as_tensor(wavs, dtype=torch.float32, device=self.device)
        return self.model(audio.clamp(-1, 1), sr).cpu().numpy()


class ParakeetASR:
    """Score one rollout group with Parakeet Ultra, using the same Polish tokenization on both sides."""

    def __init__(self, model="moondream/parakeet-ultra", device="cpu"):
        from huggingface_hub import snapshot_download
        from kestrel.models.parakeet_tdt.runtime import ParakeetTdtRuntime

        path = model if os.path.isdir(model) else snapshot_download(
            model, allow_patterns=["config.json", "model.safetensors", "tokenizer.json"]
        )
        cfg = SimpleNamespace(model_path=path, device=device, cpu_threads=min(4, torch.get_num_threads()))
        self.runtime = ParakeetTdtRuntime(cfg)
        self.device = torch.device(device)
        self.resamplers = {}

    @torch.inference_mode()
    def score_group_metrics(self, wavs, sr, text):
        audio = torch.as_tensor(wavs, dtype=torch.float32)
        if sr != 16000 and sr not in self.resamplers:
            self.resamplers[sr] = torchaudio.transforms.Resample(sr, 16000).to(self.device)
        ref = words(text)
        ref_chars = " ".join(ref)
        errors = []
        capacity = self.runtime.batch_capacity
        for batch in audio.split(capacity):
            if sr != 16000:
                batch = self.resamplers[sr](batch.to(self.device))
            batch = batch.clamp(-1, 1).cpu().numpy()
            inputs = [{"audio": w, "sample_rate": 16000} for w in batch]
            for result in self.runtime.forward("transcribe", inputs):
                if isinstance(result, Exception):
                    raise result
                hyp = words(result["text"])
                errors.append((error_rate(ref, hyp), error_rate(ref_chars, " ".join(hyp))))
        return np.asarray(errors).T

    def score_group(self, wavs, sr, text):
        return self.score_group_metrics(wavs, sr, text)[0]

    def __call__(self, wav, sr, text, lang=None):
        return float(self.score_group(wav, sr, text)[0])

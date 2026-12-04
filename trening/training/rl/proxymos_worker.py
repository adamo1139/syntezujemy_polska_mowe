"""ProxyMOS inference in an isolated PyTorch/fairseq2 environment."""
import os
import pickle
import sys
import traceback

import torch
import torch.nn as nn
import torchaudio.functional as AF


class AttentiveStatsPool(nn.Module):
    def __init__(self):
        super().__init__()
        self.att = nn.Sequential(nn.Linear(1024, 1024), nn.Tanh(), nn.Linear(1024, 1))

    def forward(self, features):
        weights = self.att(features).softmax(dim=1)
        mean = (weights * features).sum(dim=1)
        var = (weights * (features - mean[:, None]).square()).sum(dim=1)
        return torch.cat((mean, (var + 1e-6).sqrt()), dim=-1)


class ProxyMOSModel(nn.Module):
    def __init__(self):
        super().__init__()
        from fairseq2.assets.card import AssetCard
        from fairseq2.models.wav2vec2 import get_wav2vec2_model_hub

        hub = get_wav2vec2_model_hub()
        card = AssetCard("omniASR_W2V_300M", {
            "model_family": "wav2vec2", "model_arch": "large_lv60k",
        })
        self.encoder = hub.create_new_model(hub.get_model_config(card), device=torch.device("cpu"))
        self.pool = AttentiveStatsPool()
        self.head = nn.Sequential(nn.Linear(2048, 1024), nn.GELU(), nn.Linear(1024, 1))

    def forward(self, audio):
        from fairseq2.nn import BatchLayout

        batch, samples = audio.shape
        layout = BatchLayout(
            shape=(batch, samples), seq_lens=[samples] * batch,
            packed=False, device=audio.device,
        )
        return self.head(self.pool(self.encoder.extract_features(audio, layout).seqs)).squeeze(-1)


def main():
    device, checkpoint = sys.argv[1:]
    # Keep runtime messages out of the binary response stream.
    output = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    try:
        torch.set_num_threads(1)
        model = ProxyMOSModel()
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True))
        model.to(device).eval()
        pickle.dump((True, None), output)
        output.flush()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            while True:
                try:
                    wavs, sr = pickle.load(sys.stdin.buffer)
                except EOFError:
                    return
                audio = torch.as_tensor(wavs, device=device, dtype=torch.float32)
                if sr != 16000:
                    with torch.autocast("cuda", enabled=False):
                        audio = AF.resample(audio, sr, 16000)
                audio = audio.clamp(-1, 1)
                if audio.shape[-1] < 16000:
                    audio = nn.functional.pad(audio, (0, 16000 - audio.shape[-1]))
                scores = model(audio).float().cpu().numpy()
                pickle.dump((True, scores), output)
                output.flush()
    except Exception:
        pickle.dump((False, traceback.format_exc()), output)
        output.flush()
        sys.exit(1)


if __name__ == "__main__":
    main()

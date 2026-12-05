"""Batched CUDA inference for the UTMOSv2 fusion_stage3 checkpoint."""
import torch
from torch import nn
from torch.nn import functional as F
import torchaudio.functional as AF


class WaveEncoder(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.model = encoder.model

    def forward(self, wave):
        var, mean = torch.var_mean(wave, dim=-1, correction=0, keepdim=True)
        wave = (wave - mean) * torch.rsqrt(var + 1e-7)
        return self.model(wave, output_hidden_states=True).hidden_states


def crop(wave, length):
    samples = wave.shape[-1]
    extended = samples if samples > length else samples * (length // samples + 1)
    starts = torch.randint(extended - length, (len(wave), 1), device=wave.device)
    indices = starts + torch.arange(length, device=wave.device)
    return wave.gather(1, indices % samples)


class UTMOSv2:
    def __init__(self, device):
        import librosa
        import utmosv2
        from utmosv2.dataset._utils import get_dataset_map

        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("UTMOSv2 scoring requires CUDA")
        self.model = utmosv2.create_model(pretrained=True, device="cpu").eval().to(device)
        self.model.ssl.encoder = WaveEncoder(self.model.ssl.encoder)
        domains = get_dataset_map(self.model._cfg)
        self.domain = torch.zeros(1, len(domains), device=device)
        self.domain[:, domains["sarulab"]] = 1
        self.windows = [torch.hann_window(n, device=device) for n in (4096, 2048, 1024, 512)]
        mel = librosa.filters.mel(sr=16000, n_fft=4096, n_mels=512)
        self.mel = torch.from_numpy(mel).to(device)
        self.beta = torch.distributions.Beta(self.mel.new_tensor(0.4), self.mel.new_tensor(0.4))

    def spectrogram(self, wave, window):
        spec = torch.stft(wave, 4096, 32, len(window), window, pad_mode="constant", return_complex=True)
        power = self.mel @ spec.abs().square()
        db = 10 * power.clamp_min(1e-10).log10()
        return (db - db.amax(dim=(-2, -1), keepdim=True) + 80).clamp_min(0) / 80

    @torch.inference_mode()
    def score_group(self, wavs, sr):
        wave = torch.as_tensor(wavs, dtype=torch.float32, device=self.device)
        if sr != 16000:
            wave = AF.resample(wave, sr, 16000)
        ssl = crop(wave, 48000)
        images = []
        for _ in range(2):
            first = crop(wave, 22400)
            for window in self.windows:
                pair = torch.cat((first, crop(wave, 22400)))
                a, b = self.spectrogram(pair, window).chunk(2)
                weight = self.beta.sample((len(wave), 1, 1))
                mixed = (weight * a + (1 - weight) * b).unsqueeze(1)
                images.append(F.interpolate(mixed, size=(512, 512), mode="bilinear",
                                            align_corners=False, antialias=True))
        spec = torch.stack(images, dim=1).expand(-1, -1, 3, -1, -1)
        with torch.autocast("cuda"):
            scores = self.model(ssl, spec, self.domain.expand(len(wave), -1))
        return scores.flatten().float().cpu().numpy()

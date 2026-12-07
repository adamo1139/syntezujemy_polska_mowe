import torch
import torch.nn.functional as F


def noise_burst_loss(y_hat, audio):
    """Worst short HF excess per clip, relative to nearby target frames (48 kHz)."""
    frame, hop = 960, 240
    window = torch.hann_window(frame, device=y_hat.device)

    def high_band_db(wave):
        frames = F.pad(wave.float().reshape(-1, wave.shape[-1]), (frame // 2, frame // 2)).unfold(-1, frame, hop)
        spectrum = torch.fft.rfft(frames * window)
        power = spectrum[..., 320:].abs().square().sum(-1) / window.sum().square()
        return 10 * power.clamp_min(1e-14).log10()

    # Allow 10 ms of alignment slack and 6 dB above genuine sibilants in the target.
    with torch.no_grad():
        target = F.max_pool1d(high_band_db(audio).unsqueeze(1), 5, stride=1, padding=2).squeeze(1)
        threshold = (target + 6).clamp_min(-35)
    excess = (high_band_db(y_hat) - threshold).relu() / 20
    return excess.amax(dim=-1).mean()

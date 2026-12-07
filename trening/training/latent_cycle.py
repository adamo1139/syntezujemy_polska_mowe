import torch


def latent_cycle_loss(encoder, mel_transform, wave, target, lengths=None):
    """Match codec frames after decoding and re-encoding playback-range audio."""
    wave = wave.reshape(wave.shape[0], -1).float().clamp(-1, 1)
    reconstructed = encoder(mel_transform(wave))
    # A centered STFT may add a final boundary frame on an exact hop multiple.
    frames = min(target.shape[-1], reconstructed.shape[-1])
    error = (reconstructed[..., :frames] - target[..., :frames].detach()).abs().mean(dim=1)
    if lengths is None:
        return error.mean()
    hop = mel_transform.spectrogram.hop_length
    valid = torch.arange(frames, device=wave.device) * hop < lengths[:, None]
    return (error * valid).sum() / valid.sum().clamp_min(1)

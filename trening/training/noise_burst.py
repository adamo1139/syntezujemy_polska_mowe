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


def latent_burst_loss(wave, center):
    """Penalize overdrive and clipped HF energy around a verified T2L trigger."""
    segment = wave.reshape(1, -1)[:, max(0, center - 5760):center + 5760].float()
    # Raw peaks can exceed full scale by 50x. A log penalty keeps these gradients bounded.
    overdrive = segment.abs().amax().clamp_min(1).log()
    pcm = segment.clamp(-1, 1)
    return overdrive + noise_burst_loss(pcm, torch.zeros_like(pcm))


@torch.no_grad()
def evaluate_latent_bursts(decoder, cases, device):
    from training.rl.rewards import clipped_noise_burst

    decoder.eval()
    losses, detections = [], []
    for case in cases:
        wave = decoder(case["latent"].to(device)).reshape(1, -1)
        losses.append(latent_burst_loss(wave, case["center"]))
        pcm = (wave * 32768).floor().clamp(-32768, 32767) / 32768
        detections.append(clipped_noise_burst(pcm, 48000).amax() > 0)
    return torch.stack(losses).mean().item(), torch.stack(detections).sum().item()


@torch.no_grad()
def replay_schedule(decoder, cases, device, interval, seed, max_priority=None):
    """Shard scoring across ranks; sample a mixture of uniform and active cases."""
    import torch.distributed as dist

    rank, world = dist.get_rank(), dist.get_world_size()
    scores = torch.zeros(len(cases), device=device)
    modes = [(module, module.training) for module in decoder.modules()]
    decoder.eval()
    try:
        for i in range(rank, len(cases), world):
            case = cases[i]
            scores[i] = latent_burst_loss(decoder(case["latent"].to(device)), case["center"])
    finally:
        for module, training in modes:
            module.training = training
    dist.all_reduce(scores)
    scores = scores.cpu()
    if not scores.isfinite().all():
        raise FloatingPointError("Nonfinite latent replay scores")
    active = scores > 0
    weights = torch.full_like(scores, 1 / len(cases))
    count = int(active.sum())
    if 0 < count < len(cases):
        # A fraction of draws targets active cases; the rest samples the whole bank.
        fraction = 0.5
        if max_priority is not None:
            fraction = min(fraction, (max_priority - 1) * count / (len(cases) - count))
        weights = (1 - fraction) * weights + fraction * active.float() / count
    generator = torch.Generator().manual_seed(seed)
    indices = torch.multinomial(weights, interval * world, replacement=True, generator=generator)
    return indices.view(interval, world)[:, rank].tolist(), count

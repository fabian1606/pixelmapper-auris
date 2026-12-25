"""GPU-side augmentation on log1p mel power that simulates a room microphone
listening to a PA: speaker/room EQ, band-limited roll-offs, reverb tail,
noise floor, compression / AGC, gain (incl. very quiet), dropouts, plus a
small tempo change with consistently resampled labels.

All operations work on a batch `(B, T, 80)` of `log1p(power)` and act in the
power domain (`expm1`) where gains and sums are physically meaningful, then
go back with `log1p`. Every step is toggleable via `AugmentConfig`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

# ── Configuration ────────────────────────────────────────────────────────────


@dataclass
class AugmentConfig:
    """Toggles and strengths of all augmentations (moderate defaults)."""

    enabled: bool = True
    prob: float = 0.85  # chance per sample to apply the mic chain at all (rest stays clean)
    # Spectral shaping (speaker + room)
    eq: bool = True
    tilt_db: float = 6.0  # +- dB spectral tilt across the band range
    eq_bumps: int = 3  # number of random gaussian EQ bumps
    eq_bump_db: float = 5.0  # +- dB per bump
    rolloff: bool = True
    low_cut_hz: tuple[float, float] = (40.0, 140.0)  # small speakers lose the lows below this
    low_cut_prob: float = 0.5
    high_cut_hz: tuple[float, float] = (3000.0, 9000.0)  # dull mic / far field
    high_cut_prob: float = 0.4
    rolloff_db_per_oct: tuple[float, float] = (6.0, 24.0)
    # Room reverb (causal exponential tail on power)
    reverb: bool = True
    reverb_prob: float = 0.6
    rt60_s: tuple[float, float] = (0.3, 2.0)
    reverb_wet: tuple[float, float] = (0.1, 0.6)
    # Additive noise floor (pink-ish crowd/hiss)
    noise: bool = True
    noise_prob: float = 0.7
    snr_db: tuple[float, float] = (5.0, 35.0)
    noise_flutter: float = 0.6  # std of log-normal per-frame fluctuation (crowd)
    # Dynamic range compression / phone AGC
    compress: bool = True
    compress_prob: float = 0.5
    comp_ratio: tuple[float, float] = (1.5, 6.0)
    comp_threshold_db: tuple[float, float] = (-20.0, -3.0)  # relative to track loudness p90
    # Global gain
    gain: bool = True
    gain_db: tuple[float, float] = (-20.0, 20.0)
    quiet_prob: float = 0.1  # extra -10..-25 dB (very quiet room)
    # Short dropouts
    dropout: bool = True
    dropout_prob: float = 0.3
    dropout_max_spans: int = 3
    dropout_len: tuple[int, int] = (2, 12)  # frames
    # Tempo change (applied in data batching, labels resampled)
    tempo: bool = True
    tempo_range: float = 0.08  # +- relative
    # Mel geometry of the input (Harmonix: 80 bands, 22.05 kHz)
    sample_rate: float = 22050.0
    fmin: float = 0.0
    fmax: float = 11025.0

    def to_dict(self) -> dict:
        """Plain dict for checkpoints / JSON."""
        return asdict(self)


# ── Mel geometry ─────────────────────────────────────────────────────────────


def mel_center_hz(n_mels: int, fmin: float, fmax: float) -> torch.Tensor:
    """Approximate center frequencies of the mel bands (Slaney-like HTK mel)."""
    def hz_to_mel(f: float) -> float:
        return 2595.0 * math.log10(1.0 + f / 700.0)

    mels = torch.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)[1:-1]
    return 700.0 * (10.0 ** (mels / 2595.0) - 1.0)


def _uniform(shape, lo: float, hi: float, device) -> torch.Tensor:
    """U(lo, hi) samples."""
    return torch.rand(shape, device=device) * (hi - lo) + lo


def _db(x: torch.Tensor) -> torch.Tensor:
    """dB -> power factor."""
    return 10.0 ** (x / 10.0)


# ── Augmenter ────────────────────────────────────────────────────────────────


class MicAugment:
    """Applies the mic/room/PA chain to a batch of log1p mel power."""

    def __init__(self, cfg: AugmentConfig | None = None, n_mels: int = 80) -> None:
        self.cfg = cfg or AugmentConfig()
        self.n_mels = n_mels
        self.centers = mel_center_hz(n_mels, self.cfg.fmin, self.cfg.fmax)
        self.fps = self.cfg.sample_rate / 1024.0

    # ── Spectral shaping ─────────────────────────────────────────────────────

    def _eq_curve_db(self, b: int, device) -> torch.Tensor:
        """Random per-sample EQ in dB, shape (B, 1, F)."""
        cfg = self.cfg
        fc = self.centers.to(device).clamp_min(20.0)
        octv = torch.log2(fc / 1000.0)  # octaves relative to 1 kHz
        pos = torch.linspace(-1.0, 1.0, self.n_mels, device=device)
        curve = torch.zeros(b, self.n_mels, device=device)
        if cfg.eq:
            tilt = _uniform((b, 1), -cfg.tilt_db, cfg.tilt_db, device)
            curve = curve + tilt * pos
            for _ in range(cfg.eq_bumps):
                mu = _uniform((b, 1), -1.0, 1.0, device)
                width = _uniform((b, 1), 0.05, 0.4, device)
                amp = _uniform((b, 1), -cfg.eq_bump_db, cfg.eq_bump_db, device)
                curve = curve + amp * torch.exp(-0.5 * ((pos - mu) / width) ** 2)
        if cfg.rolloff:
            # Low cut: attenuation grows per octave below the cutoff.
            lc = torch.exp(_uniform((b, 1), math.log(cfg.low_cut_hz[0]), math.log(cfg.low_cut_hz[1]), device))
            slope = _uniform((b, 1), *cfg.rolloff_db_per_oct, device)
            low = (torch.log2(lc / 1000.0) - octv).clamp_min(0.0) * slope
            low = low * (torch.rand(b, 1, device=device) < cfg.low_cut_prob)
            hc = torch.exp(_uniform((b, 1), math.log(cfg.high_cut_hz[0]), math.log(cfg.high_cut_hz[1]), device))
            slope_h = _uniform((b, 1), *cfg.rolloff_db_per_oct, device)
            high = (octv - torch.log2(hc / 1000.0)).clamp_min(0.0) * slope_h
            high = high * (torch.rand(b, 1, device=device) < cfg.high_cut_prob)
            curve = curve - low.clamp_max(60.0) - high.clamp_max(60.0)
        return curve.unsqueeze(1)

    # ── Reverb ───────────────────────────────────────────────────────────────

    def _reverb(self, p: torch.Tensor) -> torch.Tensor:
        """Causal exponential decay convolution along time (per sample RT60)."""
        cfg = self.cfg
        b, t, f = p.shape
        dev = p.device
        length = int(math.ceil(cfg.rt60_s[1] * self.fps))
        rt = _uniform((b, 1), *cfg.rt60_s, dev)
        n = torch.arange(length, device=dev, dtype=p.dtype).unsqueeze(0)
        # Power decays 60 dB over RT60 seconds.
        kern = torch.exp(-n / self.fps * (6.0 * math.log(10.0)) / rt)
        kern = kern / kern.sum(dim=1, keepdim=True)  # (B, L), causal: k[0] = now
        wet = _uniform((b, 1, 1), *cfg.reverb_wet, dev)
        wet = wet * (torch.rand(b, 1, 1, device=dev) < cfg.reverb_prob)
        # Grouped conv: one group per (sample, band); flip kernel for conv1d.
        x = p.permute(0, 2, 1).reshape(1, b * f, t)
        x = F.pad(x, (length - 1, 0))
        w = kern.flip(1).repeat_interleave(f, dim=0).unsqueeze(1)  # (B*F, 1, L)
        tail = F.conv1d(x, w, groups=b * f).reshape(b, f, t).permute(0, 2, 1)
        return (1.0 - wet) * p + wet * tail

    # ── Noise ────────────────────────────────────────────────────────────────

    def _noise(self, p: torch.Tensor) -> torch.Tensor:
        """Adds a pink-ish, fluctuating broadband noise floor at a random SNR."""
        cfg = self.cfg
        b, t, f = p.shape
        dev = p.device
        fc = self.centers.to(dev).clamp_min(50.0)
        # Pink: power per Hz ~ 1/f; mel bands widen with frequency, so the band
        # power of pink noise is roughly flat-to-slightly-falling. Add a random
        # extra tilt so it ranges from hiss to rumble/crowd.
        tilt = _uniform((b, 1, 1), -1.0, 0.5, dev)
        shape = (fc / 1000.0).view(1, 1, f) ** tilt
        shape = shape / shape.mean(dim=2, keepdim=True)
        flutter = torch.exp(torch.randn(b, t, 1, device=dev) * cfg.noise_flutter)
        flutter = F.avg_pool1d(flutter.transpose(1, 2), 5, 1, 2).transpose(1, 2)
        sig = p.mean(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        snr = _db(_uniform((b, 1, 1), *cfg.snr_db, dev))
        level = sig / snr
        noise = level * shape * flutter * torch.rand(b, t, f, device=dev).mul(2.0)
        on = (torch.rand(b, 1, 1, device=dev) < cfg.noise_prob).float()
        return p + on * noise

    # ── Compression ──────────────────────────────────────────────────────────

    def _compress(self, p: torch.Tensor) -> torch.Tensor:
        """Frame-level downward compression on the (smoothed) frame loudness."""
        cfg = self.cfg
        b, t, f = p.shape
        dev = p.device
        loud = 10.0 * torch.log10(p.sum(dim=2, keepdim=True) + 1e-8)  # (B, T, 1) dB
        # Causal smoothing (~0.2 s) for attack/release.
        k = 4
        sm = F.avg_pool1d(F.pad(loud.transpose(1, 2), (k - 1, 0), mode="replicate"), k, 1).transpose(1, 2)
        ref = torch.quantile(loud.squeeze(2), 0.9, dim=1).view(b, 1, 1)
        thr = ref + _uniform((b, 1, 1), *cfg.comp_threshold_db, dev)
        ratio = _uniform((b, 1, 1), *cfg.comp_ratio, dev)
        reduce_db = (sm - thr).clamp_min(0.0) * (1.0 - 1.0 / ratio)
        on = (torch.rand(b, 1, 1, device=dev) < cfg.compress_prob).float()
        return p * _db(-reduce_db * on)

    # ── Dropouts ─────────────────────────────────────────────────────────────

    def _dropouts(self, p: torch.Tensor) -> torch.Tensor:
        """Short spans where the signal nearly vanishes (-30..-50 dB)."""
        cfg = self.cfg
        b, t, _ = p.shape
        dev = p.device
        mask = torch.ones(b, t, 1, device=dev)
        frames = torch.arange(t, device=dev).view(1, t)
        for _ in range(cfg.dropout_max_spans):
            start = torch.randint(0, max(t, 1), (b, 1), device=dev)
            length = torch.randint(cfg.dropout_len[0], cfg.dropout_len[1] + 1, (b, 1), device=dev)
            on = torch.rand(b, 1, device=dev) < cfg.dropout_prob
            span = (frames >= start) & (frames < start + length) & on
            att = _db(_uniform((b, 1), -50.0, -30.0, dev))
            mask = torch.where(span.unsqueeze(2), att.unsqueeze(2).expand(b, t, 1), mask)
        return p * mask

    # ── Entry point ──────────────────────────────────────────────────────────

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, F) log1p mel power -> augmented, same shape/dtype."""
        cfg = self.cfg
        if not cfg.enabled:
            return x
        dtype = x.dtype
        p = torch.expm1(x.float()).clamp_min(0.0)
        b = p.shape[0]
        dev = p.device
        out = p
        if cfg.eq or cfg.rolloff:
            out = out * _db(self._eq_curve_db(b, dev))
        if cfg.reverb:
            out = self._reverb(out)
        if cfg.noise:
            out = self._noise(out)
        if cfg.compress:
            out = self._compress(out)
        if cfg.gain:
            g = _uniform((b, 1, 1), *cfg.gain_db, dev)
            quiet = (torch.rand(b, 1, 1, device=dev) < cfg.quiet_prob).float()
            g = g - quiet * _uniform((b, 1, 1), 10.0, 25.0, dev)
            out = out * _db(g)
        if cfg.dropout:
            out = self._dropouts(out)
        # Keep a share of samples clean so studio-quality input stays in-distribution.
        keep = (torch.rand(b, 1, 1, device=dev) >= cfg.prob)
        out = torch.where(keep, p, out)
        return torch.log1p(out).to(dtype)


# ── Tempo change ─────────────────────────────────────────────────────────────


EVENT_KEYS = ("beat", "downbeat", "boundary")  # 0/1 impulse labels
NEAREST_KEYS = ("state",)  # categorical labels
LINEAR_KEYS = ("tension", "energy", "bars_to_drop")  # continuous labels


def resample_time(batch: dict[str, torch.Tensor], out_len: int) -> dict[str, torch.Tensor]:
    """Resamples a batch along time from its length Ts to `out_len` frames
    (tempo factor Ts / out_len): mel and continuous labels linearly, state by
    nearest neighbour, impulse labels by moving each event to its rounded new
    position (no events are lost or duplicated). bars_to_drop keeps its values
    (bar counts are tempo invariant), except that the -1 mask is resampled by
    nearest neighbour so it never gets interpolated."""
    src_len = batch["mel"].shape[1]
    if src_len == out_len:
        return batch
    out: dict[str, torch.Tensor] = {}
    dev = batch["mel"].device
    scale = out_len / src_len
    # Linear: (B, T, F) -> (B, F, T) for interpolate.
    out["mel"] = F.interpolate(batch["mel"].transpose(1, 2).float(), size=out_len, mode="linear",
                               align_corners=False).transpose(1, 2).to(batch["mel"].dtype)
    src_idx = ((torch.arange(out_len, device=dev) + 0.5) / scale).long().clamp_max(src_len - 1)
    for key, val in batch.items():
        if key == "mel":
            continue
        if key in EVENT_KEYS:
            ev = torch.zeros(val.shape[0], out_len, dtype=val.dtype, device=dev)
            bi, ti = torch.nonzero(val > 0, as_tuple=True)
            ti = torch.round(ti.float() * scale).long().clamp_max(out_len - 1)
            ev[bi, ti] = 1
            out[key] = ev
        elif key in LINEAR_KEYS:
            lin = F.interpolate(val.float().unsqueeze(1), size=out_len, mode="linear", align_corners=False)[:, 0]
            if key == "bars_to_drop":
                near = val[:, src_idx]
                lin = torch.where(near < 0, near, lin.clamp_min(0.0))
            out[key] = lin.to(val.dtype)
        elif val.dim() >= 2 and val.shape[1] == src_len:
            out[key] = val[:, src_idx]
        else:
            out[key] = val
    return out

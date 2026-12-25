"""
Bridge from the Harmonix Set mels to beat_this' input (for `eval_harmonix.py`).

Harmonix only ships 80-band Slaney mel *power* spectrograms (librosa 0.7,
SR 22050, n_fft 2048, hop 1024 = 21.5 fps, fmin 0, fmax 11025).
beat_this needs a 128-band log1p(1000·mel magnitude) at 50 fps (n_fft 1024,
hop 441, 30–11000 Hz). Two honest bridges, both lossy (= lower bounds):

* `nnls`: mel → linear magnitude by non-negative least squares
  (librosa.feature.inverse.mel_to_stft), every other FFT bin (2048 → 1024-point
  frequency grid), beat_this' mel filterbank, gain calibrated on real audio
  (`GAIN`), linear interpolation in time from 21.5 to 50 fps.
* `griffinlim`: mel → audio by Griffin-Lim (32 iterations), then beat_this' own
  spectrogram. Phase artefacts smear onsets.

`harmonix_style_mel(y)` reproduces the Harmonix mel from audio, so both
bridges can be checked on our own recordings against beat_this on the real
audio (see `eval_harmonix.py --check-bridge`).
"""
import numpy as np

SR = 22050
N_FFT = 2048
HOP = 1024
N_MELS = 80
#: Gain applied to the reconstructed magnitude before log1p(1000·x). Calibrated on four local
#: recordings (median ratio of beat_this' own mel to the bridged one: 0.040–0.042), see README.
GAIN = 0.041


def harmonix_style_mel(y: np.ndarray) -> np.ndarray:
    """Mel power spectrogram with the Harmonix parameters (80 × frames)."""
    import librosa

    return librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, power=2.0)


def _beat_this_fbank() -> np.ndarray:
    """beat_this' mel filterbank (513 freqs × 128 mels, Slaney scale, no norm)."""
    import torchaudio

    fb = torchaudio.functional.melscale_fbanks(n_freqs=513, f_min=30.0, f_max=11000.0, n_mels=128,
                                               sample_rate=SR, norm=None, mel_scale="slaney")
    return fb.numpy()


def nnls_spect(mel: np.ndarray, gain: float | None = None) -> np.ndarray:
    """beat_this-style log-mel (frames × 128 at 50 fps) from a Harmonix mel via NNLS inversion."""
    import librosa

    mag = librosa.feature.inverse.mel_to_stft(mel, sr=SR, n_fft=N_FFT, power=2.0)  # (1025, frames) magnitude
    # 2048-point bins 0, 2, 4, ... sit on the 1024-point grid; halve the magnitude (window twice as long).
    mag = 0.5 * mag[::2]
    bt = (mag.T @ _beat_this_fbank()) * (GAIN if gain is None else gain)
    t_src = np.arange(bt.shape[0]) * HOP / SR
    t_dst = np.arange(int(t_src[-1] * 50) + 1) / 50
    interp = np.stack([np.interp(t_dst, t_src, bt[:, k]) for k in range(bt.shape[1])], axis=1)
    return np.log1p(1000 * np.maximum(interp, 0)).astype(np.float32)


def griffinlim_audio(mel: np.ndarray, n_iter: int = 32) -> np.ndarray:
    """Audio from a Harmonix mel by Griffin-Lim (22050 Hz)."""
    import librosa

    return librosa.feature.inverse.mel_to_audio(mel, sr=SR, n_fft=N_FFT, hop_length=HOP, power=2.0, n_iter=n_iter)

"""
Source separation with caching: `get_stems(audio_path, track_id, model)`.

Models (`MODELS`):
* `htdemucs_6s` (default): drums, bass, vocals, guitar, piano, other (Demucs v4, MIT).
* `htdemucs_ft`: fine-tuned 4-stem bag (drums, bass, vocals, other), ~4× slower, better SDR.
* `htdemucs`: plain 4-stem model (the one `train/stems_pilot.py` used).
* `roformer`: Mel-Band RoFormer vocals (cleaner vocals / less bleed) on the mix, then
  htdemucs_6s on the RoFormer instrumental for drums, bass, guitar, piano, other
  (htdemucs' own residual vocals are added to `other`). Same six names as htdemucs_6s.
* `drumsep`: MDX23C DrumSep on the htdemucs_6s drums stem → kick, snare, toms, hh, ride, crash.

RoFormer / MDX23C run through python-audio-separator in its own venv
(`data/.tools/venv-sep`, see README) via `sep_runner.py`.

Cache: `cache/<track>/stems/<model>/<stem>.flac` (stereo, 44.1 kHz, 24 bit) and the
wall time per model in `cache/<track>/timing.json` (`separate_<model>`).

CLI:  python src/training/analyze/separate.py [--model htdemucs_6s] audio [audio ...]
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from audio_io import duration_of, load_audio, merge_json, to_mono  # noqa: E402
from common import ROOT, heavy_lock, track_cache  # noqa: E402

#: Sample rate of every stem returned / cached.
SR = 44100
#: Stem names per model.
MODELS = {
    "htdemucs_6s": ("drums", "bass", "vocals", "guitar", "piano", "other"),
    "htdemucs_ft": ("drums", "bass", "vocals", "other"),
    "htdemucs": ("drums", "bass", "vocals", "other"),
    "roformer": ("drums", "bass", "vocals", "guitar", "piano", "other"),
    "drumsep": ("kick", "snare", "toms", "hh", "ride", "crash"),
}
#: audio-separator checkpoints used by the chains (licences: README.md § LICENCES).
ROFORMER_VOCALS = "vocals_mel_band_roformer.ckpt"
DRUMSEP = "MDX23C-DrumSep-aufr33-jarredou.ckpt"
SEP_PYTHON = os.path.join(ROOT, "data", ".tools", "venv-sep", "bin", "python")
SEP_MODELS = os.path.join(ROOT, "data", ".tools", "models", "audio-separator")


# ── Cache helpers ────────────────────────────────────────────────────────────


def stem_dir(track_id: str, model: str) -> str:
    """Directory of one model's cached stems."""
    return os.path.join(track_cache(track_id), "stems", model)


def stems_exist(track_id: str, model: str = "htdemucs_6s") -> bool:
    """True when every stem of `model` is cached for the track."""
    folder = stem_dir(track_id, model)
    return all(os.path.exists(os.path.join(folder, f"{s}.flac")) for s in MODELS[model])


def cached_stems(track_id: str, model: str = "htdemucs_6s", mono: bool = True) -> dict[str, np.ndarray] | None:
    """Load cached stems without separating (None when they are not all there)."""
    if not stems_exist(track_id, model):
        return None
    folder = stem_dir(track_id, model)
    return {s: load_audio(os.path.join(folder, f"{s}.flac"), sr=SR, mono=mono)[0] for s in MODELS[model]}


def _write_stems(folder: str, stems: dict[str, np.ndarray]) -> None:
    """Write channels-last float stems as 24-bit FLAC (temp name + rename: crash-safe)."""
    os.makedirs(folder, exist_ok=True)
    for name, x in stems.items():
        tmp = os.path.join(folder, f".{name}.tmp.flac")
        sf.write(tmp, np.clip(x, -1, 1), SR, subtype="PCM_24")
        os.replace(tmp, os.path.join(folder, f"{name}.flac"))


def _log_time(track_id: str, model: str, seconds: float, audio_seconds: float, device: str) -> None:
    """Record wall time and real-time factor of one separation."""
    merge_json(os.path.join(track_cache(track_id), "timing.json"), f"separate_{model}", {
        "seconds": round(seconds, 1), "audio_seconds": round(audio_seconds, 2),
        "rtf": round(seconds / max(audio_seconds, 1e-6), 3), "device": device, "date": time.strftime("%Y-%m-%d %H:%M"),
    })


# ── Demucs ───────────────────────────────────────────────────────────────────


def _torch_device() -> str:
    """MPS on Apple silicon unless SEP_DEVICE overrides."""
    import torch

    return os.environ.get("SEP_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")


def demucs_separate(x: np.ndarray, model_name: str) -> dict[str, np.ndarray]:
    """Run a Demucs model on a channels-last 44.1 kHz signal; returns channels-last stems.

    Normalises the input like the Demucs CLI (zero mean, unit std of the mono
    reference) and undoes it on the outputs, so stems keep the input's scale.
    """
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model = get_model(model_name)
    assert model.samplerate == SR
    wav = torch.from_numpy(np.ascontiguousarray(x.T)).float()
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    wav = (wav - mean) / std
    with torch.no_grad():
        out = apply_model(model, wav[None], device=_torch_device(), split=True, overlap=0.25, progress=False)[0]
    out = out * std + mean
    return {src: out[i].cpu().numpy().T.astype(np.float32) for i, src in enumerate(model.sources)}


# ── audio-separator chains ───────────────────────────────────────────────────


def _audio_separator(src_path: str, model_file: str) -> dict[str, np.ndarray]:
    """Run one audio-separator model in the separate venv; returns channels-last stems at SR."""
    import json

    if not os.path.exists(SEP_PYTHON):
        raise RuntimeError(f"audio-separator venv missing: {SEP_PYTHON} (see README.md)")
    with tempfile.TemporaryDirectory() as tmp:
        runner = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sep_runner.py")
        # audio-separator shells out to ffmpeg: the venv's bin holds a symlink to imageio-ffmpeg's binary.
        proc = subprocess.run([SEP_PYTHON, runner, src_path, tmp, model_file, SEP_MODELS],
                              capture_output=True, text=True, check=False, env=_sep_env())
        if proc.returncode != 0:
            raise RuntimeError(f"audio-separator failed: {proc.stderr[-2000:]}")
        info = json.loads(proc.stdout.strip().splitlines()[-1])
        return {name: load_audio(path, sr=SR, mono=False)[0] for name, path in info["files"].items()}


def _sep_env() -> dict:
    """Environment for the audio-separator venv: its bin (with the ffmpeg symlink) first on PATH."""
    return dict(os.environ, PATH=os.path.dirname(SEP_PYTHON) + os.pathsep + os.environ.get("PATH", ""))


def ensure_sep_model(model_file: str) -> None:
    """Download an audio-separator checkpoint (outside the heavy lock; no-op when present)."""
    if os.path.exists(os.path.join(SEP_MODELS, model_file)):
        return
    runner = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sep_runner.py")
    proc = subprocess.run([SEP_PYTHON, runner, "--download", model_file, SEP_MODELS],
                          capture_output=True, text=True, env=_sep_env())
    if proc.returncode != 0:
        raise RuntimeError(f"download of {model_file} failed: {proc.stderr[-2000:]}")


def roformer_chain(audio_path: str, x: np.ndarray) -> dict[str, np.ndarray]:
    """RoFormer vocals + htdemucs_6s on the RoFormer instrumental (six stems)."""
    voc = _audio_separator(audio_path, ROFORMER_VOCALS)
    vocals = voc["vocals"]
    n = min(len(vocals), len(x))
    xs = x if x.shape[1] == vocals.shape[1] else np.repeat(x, vocals.shape[1], axis=1)
    inst = xs[:n] - vocals[:n]
    stems = demucs_separate(inst, "htdemucs_6s")
    # What htdemucs still calls "vocals" in the instrumental is bleed / pads: keep it in "other".
    stems["other"] = stems["other"] + stems.pop("vocals")
    stems["vocals"] = vocals[:n]
    return stems


def drumsep_chain(audio_path: str, track_id: str) -> dict[str, np.ndarray]:
    """MDX23C DrumSep on the cached (or freshly separated) htdemucs_6s drums stem."""
    get_stems(audio_path, track_id, "htdemucs_6s")
    drums_path = os.path.join(stem_dir(track_id, "htdemucs_6s"), "drums.flac")
    return _audio_separator(drums_path, DRUMSEP)


# ── Public API ───────────────────────────────────────────────────────────────


def get_stems(audio_path: str, track_id: str, model: str = "htdemucs_6s", mono: bool = True) -> dict[str, np.ndarray]:
    """Stems of a track (separating once, then from the FLAC cache).

    Args:
        audio_path: input audio (any rate / channel count).
        track_id: cache key.
        model: one of MODELS.
        mono: True returns mono float32 arrays (n,), False channels-last (n, 2).
    Returns:
        stem name → float32 signal at 44100 Hz, all of equal length.
    """
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {sorted(MODELS)}")
    cached = cached_stems(track_id, model, mono)
    if cached is not None:
        return cached
    if model == "drumsep":
        # DrumSep needs the drums stem first: separate it outside our lock (get_stems locks itself).
        get_stems(audio_path, track_id, "htdemucs_6s")
    if model in ("drumsep", "roformer"):
        ensure_sep_model(DRUMSEP if model == "drumsep" else ROFORMER_VOCALS)
    x, _ = load_audio(audio_path, sr=SR, mono=False)
    with heavy_lock(f"separate {model} {track_id}"):
        started = time.time()
        if model == "roformer":
            stems = roformer_chain(audio_path, x)
            device = "audio-separator + " + _torch_device()
        elif model == "drumsep":
            stems = drumsep_chain(audio_path, track_id)
            device = "audio-separator"
        else:
            stems = demucs_separate(x, model)
            device = _torch_device()
        took = time.time() - started
    n = min(len(v) for v in stems.values())
    stems = {k: v[:n] for k, v in stems.items() if k in MODELS[model]}
    missing = set(MODELS[model]) - set(stems)
    if missing:
        raise RuntimeError(f"{model} did not produce {sorted(missing)}")
    _write_stems(stem_dir(track_id, model), stems)
    _log_time(track_id, model, took, duration_of(audio_path), device)
    return {k: to_mono(v) if mono else v for k, v in stems.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("audio", nargs="+")
    parser.add_argument("--model", default="htdemucs_6s", choices=sorted(MODELS))
    args = parser.parse_args()
    for path in args.audio:
        tid = os.path.splitext(os.path.basename(path))[0]
        t0 = time.time()
        stems = get_stems(path, tid, args.model)
        levels = {k: round(float(20 * np.log10(np.sqrt(np.mean(v ** 2)) + 1e-9)), 1) for k, v in stems.items()}
        print(f"{tid} [{args.model}] {time.time() - t0:.0f}s  rms dB {levels}", flush=True)


if __name__ == "__main__":
    main()

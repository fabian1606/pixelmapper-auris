"""Offline tuning aid: which role-level / role-tilt changes bring the frame
distribution of the spectral shape closest to real music?

    $PY src/training/gen/render/tune_levels.py --tag s2            # fit per genre
    $PY src/training/gen/render/tune_levels.py --tag s2 --eval     # current state only

Works on the per-stem mel powers stored by diag_stems.py (no rendering):
stems are re-mixed in the mel power domain with a gain (dB) per role class
and a spectral tilt (dB/octave around 1 kHz) for the pitched classes. The
loss compares, per control band (tonal.CONTROL_BANDS), the 10th / 50th / 90th
percentile over frames of "band dB minus frame mean dB" with Harmonix
(reference percentiles cached in the diag folder), plus a small penalty on
the parameter size. The result is a SUGGESTION that is transferred by hand
into layer_fx.ROLE_LEVEL_DB / STYLE_LEVEL_DB and presets_fx (tone shelves);
it is not read by the renderer.
"""

import os
import sys

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "train")))

import argparse  # noqa: E402
import glob  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from gen.render import tonal  # noqa: E402
from gen.render.diag_stems import BASE, GENRES, load_track  # noqa: E402

# Role classes that share one gain (and tilt) parameter.
CLASSES = {
    "kick": ("kick",), "bass": ("bass", "sub_bass"), "snare": ("snare", "clap", "rim", "tom_low", "tom_mid", "tom_high"),
    "cym": ("hat_closed", "hat_open", "ride", "crash", "shaker", "tambourine", "perc"),
    "keys": ("pad", "chords", "piano", "organ"), "synth": ("pluck", "arp", "lead"),
    "guitar": ("guitar_strum", "guitar_riff"), "vocal": ("vocal",),
    "fx": ("fx_riser", "fx_downlifter", "fx_impact", "fx_noise_sweep"),
}
TILT_CLASSES = ("bass", "keys", "synth", "guitar", "vocal", "snare")
ROLE_CLASS = {r: c for c, rs in CLASSES.items() for r in rs}
PCTS = (10, 50, 90)


def frame_stats(p: np.ndarray) -> np.ndarray:
    """(3, n_control) percentiles over frames of band dB - frame mean dB."""
    tot = p.sum(axis=1)
    p = p[tot > np.percentile(tot, 95) * 1e-5]
    db = 10.0 * np.log10(p + 1e-13 * float(np.percentile(tot, 95)))
    rel = db - db.mean(axis=1, keepdims=True)
    return np.stack([tonal.control(np.percentile(rel, q, axis=0)) for q in PCTS])


def harmonix_stats(n: int = 60) -> np.ndarray:
    """Mean per-track `frame_stats` of Harmonix (cached)."""
    path = os.path.join(BASE, "harmonix_frame_stats.npy")
    if os.path.exists(path):
        return np.load(path)
    import features

    files = sorted(glob.glob(os.path.join(features.HARMONIX_MELS, "*-mel.npy")))
    files = files[::max(len(files) // n, 1)][:n]
    st = np.mean([frame_stats(np.load(f).T.astype(np.float64)[::2]) for f in files], axis=0)
    np.save(path, st)
    return st


def prepare(track: dict) -> list[tuple[str, np.ndarray]]:
    """[(class, mel power (T/2, 80) float64)] summed per role class."""
    acc: dict[str, np.ndarray] = {}
    for lid, p in track["layers"].items():
        c = ROLE_CLASS.get(track["meta"]["layers"][lid]["role"], "synth")
        q = p[::2].astype(np.float64)
        acc[c] = q if c not in acc else acc[c] + q
    return list(acc.items())


def remix(parts, gains: dict, tilts: dict) -> np.ndarray:
    """Mel power of the re-mixed track."""
    octs = np.log2(np.maximum(tonal.band_centres(), 20.0) / 1000.0)
    total = 0.0
    for c, p in parts:
        g = gains.get(c, 0.0) + tilts.get(c, 0.0) * octs
        total = total + p * (10.0 ** (g / 10.0))[None, :]
    return total


def loss_of(tracks_parts, gains, tilts, ref) -> float:
    """Mean squared percentile deviation (dB^2), median weighted double."""
    w = np.array([0.5, 1.0, 0.5])[:, None]
    return float(np.mean([np.mean(w * (frame_stats(remix(tp, gains, tilts)) - ref) ** 2) for tp in tracks_parts]))


def fit(tracks_parts, ref, reg: float = 0.05):
    """Powell search over class gains and tilts; returns (gains, tilts, loss0, loss1)."""
    classes = sorted({c for tp in tracks_parts for c, _ in tp})
    tcl = [c for c in classes if c in TILT_CLASSES]

    def unpack(v):
        return dict(zip(classes, v[:len(classes)])), dict(zip(tcl, v[len(classes):]))

    def f(v):
        g, t = unpack(v)
        return loss_of(tracks_parts, g, t, ref) + reg * float(np.sum(v[:len(classes)] ** 2)) / len(classes) \
            + reg * 4.0 * float(np.sum(v[len(classes):] ** 2))

    x0 = np.zeros(len(classes) + len(tcl))
    bounds = [(-12, 12)] * len(classes) + [(-2.0, 3.0)] * len(tcl)
    r = minimize(f, x0, method="Powell", bounds=bounds, options={"maxiter": 4000, "xtol": 0.05, "ftol": 1e-3})
    g, t = unpack(r.x)
    return g, t, loss_of(tracks_parts, {}, {}, ref), loss_of(tracks_parts, g, t, ref)


def main() -> None:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="s2")
    ap.add_argument("--eval", action="store_true", help="only print the current deviation")
    a = ap.parse_args()
    ref = harmonix_stats()
    tracks = [load_track(p) for p in sorted(glob.glob(os.path.join(BASE, a.tag, "*_*.npz")))]
    fmt = lambda v: " ".join(f"{x:>+6.1f}" for x in v)  # noqa: E731
    print("control bands (Hz): " + " ".join(f"{f:>6.0f}" for f in tonal.control_freqs()))
    print("Harmonix p10 " + fmt(ref[0]) + "\n         p50 " + fmt(ref[1]) + "\n         p90 " + fmt(ref[2]))
    for g in GENRES:
        tp = [prepare(t) for t in tracks if t["meta"]["genre"] == g]
        if not tp:
            continue
        cur = np.mean([frame_stats(remix(x, {}, {})) for x in tp], axis=0) - ref
        print(f"\n== {g} ({len(tp)} tracks): ours - Harmonix now")
        for i, q in enumerate(PCTS):
            print(f"   p{q:<3d} {fmt(cur[i])}")
        if a.eval:
            continue
        gains, tilts, l0, l1 = fit(tp, ref)
        new = np.mean([frame_stats(remix(x, gains, tilts)) for x in tp], axis=0) - ref
        print(f"   fit: loss {l0:.1f} -> {l1:.1f} dB^2")
        print("   gains dB   " + ", ".join(f"{k} {v:+.1f}" for k, v in gains.items()))
        print("   tilt dB/oct " + ", ".join(f"{k} {v:+.2f}" for k, v in tilts.items()))
        for i, q in enumerate(PCTS):
            print(f"   p{q:<3d} {fmt(new[i])}")


if __name__ == "__main__":
    main()

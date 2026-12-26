"""Live beat and bar against Beat This (offline) and Beat This! Live (paper, section 7.4).

78 real songs with beats set by people that none of the systems was trained on:
* rwc-g     58 pieces of the RWC Genre database (not among the 15 training sets of Beat This; never loaded by our training)
* harmonix  our 20 test songs that are validation songs of Beat This. Harmonix is published as mel spectrograms only, so both Beat
            This models get a converted spectrogram there: a lower bound for them.
Metric: mir_eval F-measure, +-70 ms, first 5 s left out, mean over songs; differences by paired bootstrap over songs. Our networks
run with the live bar tracker (pixelmapper_auris.bars). Beat This runs with its own peak picking, the live one causally as published.

Needs `git clone https://github.com/CPJKU/beat_this_live` and its checkpoints (link in its README), and single.split of
https://github.com/CPJKU/beat_this_annotations (harmonix) as `harmonix.split`:

    PATTERN_SET=v4 $PY src/training/bench/beat.py --live <clone> --checkpoints <folder> --split harmonix.split [--large]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src" / "training"), str(ROOT / "src" / "training" / "analyze"), str(ROOT / "src")]

import mir_eval
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

import eval_harmonix
import harmonix_mel
from gen.pattern import rwc
from gen.pattern.common import FPS, HARMONIX_CACHE, RUNS
from gen.pattern.pattern_data import iter_full_tracks, load_real
from gen.pattern.pattern_model import load_checkpoint
from pixelmapper_auris.bars import BarTracker

OURS = {"v9": "v8-grid", "v9.1": "v10-grid"}  # version -> its beat network
CPU = torch.device("cpu")


def f_measure(ref: np.ndarray, est: np.ndarray) -> float:
    """Beat F-measure of mir_eval."""
    trim = lambda v: mir_eval.beat.trim_beats(np.sort(np.asarray(v, float)))  # noqa: E731
    return float(mir_eval.beat.f_measure(trim(ref), trim(est)))


def load_songs(split: Path) -> list[SimpleNamespace]:
    """The 78 songs with their mel features and human beats."""
    theirs = {x.split()[0] for x in split.read_text().splitlines() if x.split()[1] == "val"}
    songs = []
    for name, t in load_real(HARMONIX_CACHE, ("test",))[0].items():
        if name in theirs:
            beats, downs, _, _ = eval_harmonix.load_truth(name)
            songs.append(SimpleNamespace(name=name, group="harmonix", genre="", mel=t.mel, length=t.length, beats=beats, downs=downs))
    kind = {r["RWCID"]: r["GenreMain"] for r in csv.DictReader((rwc.RWC / "rwc-annotations" / "metadata.csv").open(), delimiter=";")}
    for path in sorted(rwc.OUT.glob("RWC_G*.npz")):
        with np.load(path) as z:
            mel = z["mel"]
        rows = [x.split(";") for x in next((rwc.NOTES / "beats").glob(f"*/{path.stem}*")).read_text().split()[1:]]
        songs.append(SimpleNamespace(name=path.stem, group="rwc-g", genre=kind[path.stem], mel=mel, length=len(mel),
                                     beats=np.array([float(t) for t, _ in rows]), downs=np.array([float(t) for t, k in rows if int(k) == 1])))
    return songs


@torch.no_grad()
def ours(run: str, songs: list) -> dict[str, list[float]]:
    """One of our beat networks with the live bar tracker: beat F, downbeat F, jumps of the count per minute."""
    net, _ = load_checkpoint(str(RUNS / run / "final.pt"))
    out = {}
    for group, mel in iter_full_tracks(songs, CPU, batch_size=2, agc=True):
        p = torch.sigmoid(net(mel)[:, :2]).numpy()
        for i, s in enumerate(group):
            tracker = BarTracker(FPS)
            beats = [b for x, y in zip(*p[i, :, : s.length]) if (b := tracker.push(float(x), float(y)))]
            jumps = sum(b.in_bar != a.in_bar % a.meter + 1 for a, b in zip(beats, beats[1:]))
            out[s.name] = [f_measure(s.beats, [b.time for b in beats]), f_measure(s.downs, [b.time for b in beats if b.in_bar == 1]), jumps / (s.length / FPS / 60)]
    return out


def causal_attention(everywhere):  # noqa: ANN001, ANN201
    """The causal window of Beat This! Live (keys q - W .. q) without flex_attention, which needs a GPU."""

    def forward(self, q, k, v, use_kv_cache=False):  # noqa: ANN001, ANN202
        w = self.sw_attention_window_size
        if w == 0:  # attention over the frequency bands
            return everywhere(self, q, k, v, use_kv_cache)
        parts = []
        for a in range(0, q.shape[2], 1024):
            b, s = min(a + 1024, q.shape[2]), max(0, a - w)
            i, j = torch.arange(a, b)[:, None], torch.arange(s, b)[None]
            parts.append(F.scaled_dot_product_attention(q[:, :, a:b], k[:, :, s:b], v[:, :, s:b], attn_mask=(j <= i) & (j >= i - w)))
        return torch.cat(parts, 2)

    return forward


@torch.no_grad()
def beat_this(songs: list, live: Path, checkpoints: Path, large: bool) -> dict[str, dict[str, list[float]]]:
    """Offline Beat This (installed package) and Beat This! Live (its own clone of the package, loaded afterwards)."""
    from beat_this.inference import Audio2Frames
    from beat_this.model.postprocessor import Postprocessor

    audio = {}
    for z in rwc.RWC.glob("RWC-G*.zip"):
        box = zipfile.ZipFile(z)
        audio.update({os.path.basename(n).split(".")[0]: (box, n) for n in box.namelist() if n.lower().endswith((".wav", ".flac")) and "__MACOSX" not in n})
    offline, pick = Audio2Frames(checkpoint_path="single_final0", device="cpu"), Postprocessor(type="minimal")
    spect, out = {}, {"beat_this": {}}
    grade = lambda s, r: [f_measure(s.beats, r[0]), f_measure(s.downs, r[1])]  # noqa: E731
    for s in songs:
        if s.name in audio:
            box, name = audio[s.name]
            x, rate = sf.read(io.BytesIO(box.read(name)), dtype="float64", always_2d=True)
            spect[s.name] = offline.signal2spect(x.mean(1), rate)
        else:
            spect[s.name] = torch.tensor(harmonix_mel.nnls_spect(eval_harmonix.load_mel(s.name)), dtype=torch.float32)
        out["beat_this"][s.name] = grade(s, pick(*offline.spect2frames(spect[s.name])))

    for name in [m for m in sys.modules if m.split(".")[0] == "beat_this"]:
        del sys.modules[name]
    sys.path.insert(0, str(live))
    import beat_this.model.roformer as attention
    from beat_this.inference import load_model
    from beat_this.model.postprocessor import Postprocessor as LivePick

    attention.Attend.forward = causal_attention(attention.Attend.forward)
    pick = LivePick(type="shifted_causal_local_max")
    for name in ("beat_this_live", *(["beat_this_live_large"] if large else [])):
        net, hp = load_model(str(checkpoints / f"{name}.ckpt"), "cpu", return_hparams=True)
        out[name] = {}
        for s in songs:
            r = net(spect[s.name][None])
            out[name][s.name] = grade(s, [v[0] for v in pick(r["beat"], r["downbeat"], shift=-hp["label_shift"])])
        print(f"[beat] {name} done", flush=True)
    return out


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", type=Path, required=True)
    ap.add_argument("--checkpoints", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--large", action="store_true")
    args = ap.parse_args()
    songs = load_songs(args.split)
    R = {v: ours(run, songs) for v, run in OURS.items()} | beat_this(songs, args.live, args.checkpoints, args.large)
    rng, table = np.random.default_rng(0), {}
    groups = {"harmonix": lambda s: s.group == "harmonix", "rwc dance": lambda s: s.genre == "Dance",
              "rwc other": lambda s: s.group == "rwc-g" and s.genre != "Dance"}
    groups |= {f"rwc {g.lower()}": (lambda s, g=g: s.genre == g) for g in ("Rock", "Popular", "Latin", "Jazz", "World")}
    for title, inside in groups.items():
        names = [s.name for s in songs if inside(s)]
        base, draws = np.array([R["v9.1"][n][:2] for n in names]), rng.integers(0, len(names), (2000, len(names)))
        table[title] = {"songs": len(names)}
        for k in R:
            a = np.array([R[k][n] for n in names], float)
            d = (a[:, :2] - base)[draws].mean(1)
            row = {"beat": a[:, 0].mean(), "downbeat": a[:, 1].mean(), "downbeat_minus_v9.1": [np.quantile(d[:, 1], q) for q in (0.025, 0.975)],
                   "beat_minus_v9.1": [np.quantile(d[:, 0], q) for q in (0.025, 0.975)]}
            row |= {"jumps_per_minute": a[:, 2].mean()} if a.shape[1] > 2 else {}
            table[title][k] = {x: np.round(y, 4).tolist() for x, y in row.items()}
            print(f"{title:12s} {k:22s} beat {row['beat']:.3f} downbeat {row['downbeat']:.3f}", flush=True)
    (ROOT / "results" / "beat.json").write_text(json.dumps({"groups": table, "songs": R}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

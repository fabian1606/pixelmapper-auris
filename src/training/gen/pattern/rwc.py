"""RWC Music Database (CC BY-NC 4.0) as training songs: real recordings whose instruments exist as aligned, hand-checked MIDI.

note_rules.py computes joins, drop-outs, pattern switches and drum fills from the notes; the marks are reliable, but only about a
third of the switches and fills is found, so "nothing marked" counts little there (NEG). Tension and releases are not labelled.
Only pieces with drums of the popular genres are used (no classical, traditional, a cappella ...). Every 7th piece is held out.

    prepare()   labels + mel features of all pieces whose audio is there -> pattern/external/rwc/<id>.npz (resumable)
    load_rwc()  -> (train, held out) as PTracks; their rows carry RWC_ROW in the `state` column

Usage (repo root): PATTERN_SET=v4 $PY src/training/gen/pattern/rwc.py [--labels-only]
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import csv
import io
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

from gen.pattern.common import DATA, EVENTS, FPS, SAMPLES, SL_EVENT, SL_SAL
from gen.pattern.note_rules import Voice, events
from gen.pattern.pattern_data import COL, N_COLS, PTrack
from gen.pattern.pattern_loss import EVENT_POS
from gen.pattern.targets import salience_window, soft_events

RWC = SAMPLES / "gen" / "melody-sets" / "rwc"
NOTES = RWC / "rwc-annotations" / "01_annotations_preprocessed"
OUT = DATA / "external" / "rwc"
GENRES = {"Popular", "Rock", "Dance", "Jazz", "Latin", "World"}
RWC_ROW = 128  # value of the state column (multitrack rows use 32 and 64)
NEG = {"switch": 0.35, "deviation": 0.35, "enter": 0.7, "leave": 0.7, "release": 0.0}
DRUMS = {"kick": ({35, 36}, 1.0), "snare": ({37, 38, 39, 40}, 0.8), "hat": ({42, 44, 46}, 0.35), "tom": ({41, 43, 45, 47, 48, 50}, 0.5), "ride": ({51, 53, 59}, 0.35),
         "perc": (set(range(54, 88)) - {55, 57, 59}, 0.3)}  # crashes are left out: single hits
FAMILY = {0: 0.7, 1: 0.4, 2: 0.6, 3: 0.75, 4: 1.0, 5: 0.6, 6: 0.6, 7: 0.7, 8: 0.7, 9: 0.7, 10: 0.8, 11: 0.55, 12: 0.4, 13: 0.6, 14: 0.4, 15: 0.3}  # program // 8


def pieces() -> list[dict]:
    """Rows of metadata.csv."""
    return list(csv.DictReader((RWC / "rwc-annotations" / "metadata.csv").open(), delimiter=";"))


def voices(path: str) -> list[Voice]:
    """Instruments of an aligned MIDI file, drums split into kick, snare, hats, toms ..."""
    import mido

    m, out = mido.MidiFile(path), []
    tempo = sorted((t, x.tempo) for tr in m.tracks for t, x in _absolute(tr) if x.type == "set_tempo") or [(0, 500000)]
    ticks, secs = [tempo[0][0]], [0.0]
    for (a, u), (b, _) in zip(tempo, tempo[1:]):
        ticks.append(b)
        secs.append(secs[-1] + (b - a) * u / 1e6 / m.ticks_per_beat)

    def at(t: int) -> float:
        i = int(np.searchsorted(ticks, t, side="right")) - 1
        return secs[max(i, 0)] + (t - ticks[max(i, 0)]) * tempo[max(i, 0)][1] / 1e6 / m.ticks_per_beat

    for tr in m.tracks:
        on, notes, volume, loud, program, channel = {}, [], 100, 127, 0, None
        for t, x in _absolute(tr):
            if x.type == "program_change":
                program = x.program
            elif x.type == "control_change" and x.control in (7, 11):
                volume, loud = (x.value, loud) if x.control == 7 else (volume, x.value)
            elif x.type == "note_on" and x.velocity:
                on.setdefault(x.note, (t, x.velocity * volume / 100 * loud / 127))
                channel = x.channel
            elif x.type in ("note_off", "note_on") and x.note in on:
                a, v = on.pop(x.note)
                notes.append((at(a), at(t), x.note, v))
        if len(notes) < 4:
            continue
        n = np.array(sorted(notes))
        strength = lambda q: float((np.mean(q[:, 3]) / 90) ** 1.2)  # noqa: E731  loudness ~ amplitude ** 0.6, amplitude ~ velocity ** 2
        if channel == 9 or "DRUM" in tr.name.upper():
            for name, (keys, w) in DRUMS.items():
                q = n[np.isin(n[:, 2], list(keys))]
                if len(q):
                    out.append(Voice(f"drums.{name}", True, w * strength(q), q))
        elif program < 120:  # 120+ are noises
            sings = "MELODY" in tr.name.upper() or "VOC" in tr.name.upper()
            out.append(Voice(tr.name.strip() or f"program {program}", False, (1.0 if sings else FAMILY[program // 8]) * strength(n), n, sings))
    return out


def _absolute(track) -> list[tuple[int, object]]:
    """[(ticks since the start, message)]."""
    t, out = 0, []
    for x in track:
        t += x.time
        out.append((t, x))
    return out


def bar_lines(piece: str) -> np.ndarray:
    """Bar lines (s) with the end of the last bar."""
    rows = [r.split(";") for r in next((NOTES / "beats").glob(f"*/{piece}*")).read_text().split()[1:]]
    down = np.array([float(t) for t, b in rows if int(b) == 1])
    return np.append(down, down[-1] + np.median(np.diff(down)))


def labels(piece: str) -> dict[str, list[tuple[float, float]]] | None:
    """Events of a piece; None when it has no drums or no usable bars."""
    v = voices(str(next((NOTES / "MIDI_aligned").glob(f"*/{piece}.mid"))))
    if sum(len(x.notes) for x in v if x.drum) < 300:
        return None
    return events(v, bar_lines(piece))


def delay(logmel: np.ndarray, hits: np.ndarray) -> float:
    """Seconds the drums sound later (or earlier) than the MIDI says, in whole frames up to +-2 (our own tracks: 0)."""
    rise = np.maximum(np.diff(logmel, axis=0), 0).sum(1)
    f = np.round(hits * FPS).astype(int) - 1
    f = f[(f > 4) & (f < len(rise) - 4)]
    lags = np.arange(-2, 3)
    return float(lags[int(np.argmax([rise[f + k].mean() for k in lags]))] / FPS) if len(f) > 30 else 0.0


def prepare() -> int:
    """Labels and features of every usable piece whose audio is downloaded."""
    import soundfile as sf

    import features

    OUT.mkdir(parents=True, exist_ok=True)
    rows = {p["RWCID"]: p for p in pieces() if p["GenreMain"] in GENRES and p["CollID"] in "GPR"}
    done = 0
    for z in sorted(RWC.glob("RWC-*.zip")):
        try:
            box = zipfile.ZipFile(z)
        except zipfile.BadZipFile:
            print(f"[rwc] {z.name} is not complete yet")
            continue
        for name in box.namelist():
            piece = os.path.basename(name).split(".")[0]
            if piece not in rows or not name.lower().endswith((".wav", ".flac")) or "__MACOSX" in name:
                continue
            path = OUT / f"{piece}.npz"
            ev = None if path.exists() else labels(piece)
            if ev is not None:
                x, sr = sf.read(io.BytesIO(box.read(name)), dtype="float64", always_2d=True)
                p = features.audio_to_logmel(x.mean(1), sr, log=False)
                lv = features.frame_levels(p)
                g = float(np.clip(-20 - lv[lv > features.AGC_SILENT_DB].mean(), -40, 60))
                mids = str(next((NOTES / "MIDI_aligned").glob(f"*/{piece}.mid")))
                late = delay(np.log1p(p * 10 ** (g / 10)), np.concatenate([v.notes[:, 0] for v in voices(mids) if v.name in ("drums.kick", "drums.snare")] or [np.zeros(0)]))
                ev = {k: [(t + late, z) for t, z in v] for k, v in ev.items()}
                tmp = path.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, mel=np.log1p(p * 10 ** (g / 10)).astype(np.float16), genre=rows[piece]["GenreSub"], bars=bar_lines(piece) + late, late=late,
                                    **{k: np.array(v, np.float32).reshape(-1, 2) for k, v in ev.items()})
                os.replace(tmp, path)
            done += path.exists()
    print(f"[rwc] {done} pieces ready")
    return done


def load_rwc() -> tuple[list[PTrack], list[PTrack]]:
    """(training pieces, held-out pieces)."""
    train, held = [], []
    for path in sorted(OUT.glob("RWC_*.npz")):
        if ".tmp" in path.name:
            continue
        with np.load(path) as z:
            mel, n = z["mel"], len(z["mel"])
            imp = np.zeros((len(EVENTS), n), np.uint8)
            for k, e in enumerate(EVENTS):
                for t, s in z[e] if e in z.files else ():
                    f = min(max(int(round(t * FPS)), 0), n - 1)
                    imp[k, f] = max(imp[k, f], max(1, int(round(255 * s))))
            genre = str(z["genre"])
        lab = np.zeros((n, N_COLS), np.uint8)
        lab[:, COL["soft"]], lab[:, COL["salw"]] = soft_events(imp).T, salience_window(imp).T
        lab[:, COL["state"].start] = RWC_ROW
        (held if int(path.stem[-3:]) % 7 == 0 else train).append(PTrack(path.stem, mel, lab, False, imp, genre))
    return train, held


def rwc_loss(z: torch.Tensor, lab: torch.Tensor) -> torch.Tensor:
    """Joins, drop-outs, switches and fills with their size; releases and everything else stay out."""
    neg = torch.tensor([NEG[e] for e in EVENTS], device=z.device)[:, None]
    real = (lab[:, :, COL["state"]] == RWC_ROW).float().transpose(1, 2)  # not the padding
    y = lab[:, :, COL["soft"]].float().transpose(1, 2) / 255
    s = lab[:, :, COL["salw"]].float().transpose(1, 2) / 255
    m = real * (neg > 0)
    b = F.binary_cross_entropy_with_logits(z[:, SL_EVENT], y, pos_weight=torch.tensor(EVENT_POS, device=z.device), reduction="none")
    ev = (b * torch.where(y > 0, 1 + 2 * s, neg) * m).sum() / m.sum().clamp_min(1) * 2
    ms = m * (s > 0)
    return ev + 0.8 * (F.smooth_l1_loss(torch.sigmoid(z[:, SL_SAL]), s, beta=0.1, reduction="none") * ms).sum() / ms.sum().clamp_min(1)


def evaluate(runs: list[str]) -> None:
    """Best threshold on the training pieces, then found / right / chance on the held-out ones (+-1 s, causal decoder)."""
    from gen.pattern.common import CHANNELS
    from gen.pattern.decode import FALL, stream_events
    from gen.pattern.listener_errors import match
    from gen.pattern.listener_eval import predict

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    train, held = load_rwc()
    train = train[::3]
    print(f"[rwc] {len(held)} held-out pieces")
    for run in runs:
        P = predict(run, train + held, dev)

        def tally(tracks: list, e: str, thr: float, shift: float = 0.0) -> np.ndarray:
            c = np.zeros(3)
            for t in tracks:
                est = np.asarray(stream_events(P[t.name][CHANNELS.index(e)], thr, fall=FALL)[0], float)
                if shift and len(est):
                    est = np.sort((est + shift * t.length) % t.length)
                ref = np.nonzero(t.imp[EVENTS.index(e)])[0]
                a, _ = match(ref / FPS, est / FPS)
                c += [a.sum(), len(ref), len(est)]
            return c

        f1 = lambda c: 2 * c[0] / max(c[1] + c[2], 1)  # noqa: E731
        out = {}
        for e in ("enter", "leave", "switch", "deviation"):
            thr = max(np.arange(0.2, 0.95, 0.05), key=lambda x: f1(tally(train, e, x)))
            c, r = tally(held, e, thr), np.mean([tally(held, e, thr, s) for s in np.linspace(0.15, 0.85, 8)], axis=0)
            out[e] = f"F {f1(c):.3f} (chance {f1(r):.3f}) found {c[0] / max(c[1], 1):.0%} right {c[0] / max(c[2], 1):.0%}"
        print(f"[rwc] {run}: " + " | ".join(f"{k} {v}" for k, v in out.items()), flush=True)


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels-only", action="store_true", help="only print how many events the rules find")
    ap.add_argument("--eval", nargs="+", metavar="RUN", help="compare runs on the held-out pieces")
    args = ap.parse_args()
    if args.eval:
        evaluate(args.eval)
        return 0
    if not args.labels_only:
        prepare()
        return 0
    tot, minutes, n = dict.fromkeys(EVENTS, 0), 0.0, 0
    for p in pieces():
        if p["GenreMain"] in GENRES and p["CollID"] in "GPR" and (ev := labels(p["RWCID"])) is not None:
            n, minutes = n + 1, minutes + float(p["duration"]) / 60
            for k, v in ev.items():
                tot[k] += len(v)
            if p["GenreMain"] == "Dance":
                print(p["RWCID"], p["GenreSub"], {k: len(v) for k, v in ev.items()})
    print(f"{n} pieces, {minutes:.0f} min, per minute " + ", ".join(f"{k} {v / minutes:.2f}" for k, v in tot.items() if v))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Tiny standard-MIDI-file writer (type 1) for scores; no dependencies.

Layout: track 0 = conductor (time signature, tempo map, key, section
markers), one track per layer (track name = layer id). Drum layers use
channel 10 (index 9) with General MIDI drum notes; other layers get
channels in layer order (skipping 9) and a GM program per role.

Timing: 480 ticks per quarter note. The tempo map has one tempo event per
counted beat (so human tempo drift is exact). Tick 0 is time 0: a one-bar
pre-roll whose tempo is chosen so that it lasts exactly the lead-in silence
(Score.beat_times[0]) puts the first downbeat on bar 2 of the file. Note
times include micro-timing (t, not grid_t). Automation is not exported.
"""

from __future__ import annotations

import struct

import numpy as np

from gen.score import Score

TPQ = 480
GM_PROGRAM = {"bass": 33, "sub_bass": 38, "pad": 89, "chords": 81, "piano": 0, "organ": 16, "pluck": 45, "arp": 81,
              "lead": 80, "guitar_strum": 25, "guitar_riff": 29, "vocal": 52, "fx_riser": 122, "fx_downlifter": 122,
              "fx_impact": 118, "fx_noise_sweep": 122}


def _vlq(n: int) -> bytes:
    """MIDI variable-length quantity."""
    n = max(0, int(n))
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append(0x80 | (n & 0x7F))
        n >>= 7
    return bytes(reversed(out))


def _track(events: list[tuple[int, int, bytes]]) -> bytes:
    """Chunk from (tick, order, raw event bytes) with delta times."""
    events.sort(key=lambda e: (e[0], e[1]))
    data = bytearray()
    last = 0
    for tick, _, raw in events:
        data += _vlq(tick - last) + raw
        last = tick
    data += _vlq(0) + b"\xff\x2f\x00"
    return b"MTrk" + struct.pack(">I", len(data)) + bytes(data)


class _TickMap:
    """Seconds -> ticks through the per-beat tempo map (with the pre-roll bar)."""

    def __init__(self, score: Score):
        num, den = score.time_signature
        self.q_per_beat = 1.5 if (num, den) == (6, 8) else 4.0 / den  # quarters per counted beat
        bpb = max(score.beat_in_bar)  # counted beats per bar
        self.bpb = bpb
        bt = np.asarray(score.beat_times, dtype=np.float64)
        # Extend by one beat so the last bar end / tails map too.
        last = bt[-1] - bt[-2] if len(bt) > 1 else 0.5
        self.bt = np.concatenate([[0.0], bt, [bt[-1] + last]])
        pre = bpb * self.q_per_beat * TPQ  # pre-roll ticks
        self.ticks = np.concatenate([[0.0], pre + np.arange(len(bt) + 1) * self.q_per_beat * TPQ])

    def __call__(self, t: float) -> int:
        bt, tk = self.bt, self.ticks
        if t >= bt[-1]:
            return int(round(tk[-1] + (t - bt[-1]) / (bt[-1] - bt[-2]) * (tk[-1] - tk[-2])))
        i = int(np.searchsorted(bt, t, side="right") - 1)
        i = max(0, i)
        return int(round(tk[i] + (t - bt[i]) / max(1e-9, bt[i + 1] - bt[i]) * (tk[i + 1] - tk[i])))

    def tempo_events(self) -> list[tuple[int, int, bytes]]:
        """Set-tempo events (microseconds per quarter) for every segment."""
        out = []
        for i in range(len(self.bt) - 1):
            dt = self.bt[i + 1] - self.bt[i]
            dq = (self.ticks[i + 1] - self.ticks[i]) / TPQ
            us = int(round(max(1e-6, dt) / max(1e-9, dq) * 1e6))
            us = min(max(us, 1), 0xFFFFFF)
            out.append((int(round(self.ticks[i])), 0, b"\xff\x51\x03" + us.to_bytes(3, "big")))
        return out


def write_midi(score: Score, path: str) -> None:
    """Write the score as a type-1 MIDI file."""
    tm = _TickMap(score)
    num, den = score.time_signature
    conductor = [(0, 0, b"\xff\x58\x04" + bytes([num, {2: 1, 4: 2, 8: 3}.get(den, 2), 24, 8]))]
    conductor += tm.tempo_events()
    tonic, mode = score.key.get("tonic", 0), score.key.get("mode", "major")
    minor = mode in ("minor", "dorian", "phrygian", "harmonic_minor")
    fifths = {0: 0, 7: 1, 2: 2, 9: 3, 4: 4, 11: 5, 6: 6, 1: -5, 8: -4, 3: -3, 10: -2, 5: -1}[(tonic + (3 if minor else 0)) % 12]
    conductor.append((0, 1, b"\xff\x59\x02" + struct.pack("b", fifths) + bytes([1 if minor else 0])))
    for sec in score.sections:
        txt = sec.name.encode()
        conductor.append((tm(sec.t_start), 2, b"\xff\x06" + _vlq(len(txt)) + txt))
    tracks = [_track(conductor)]
    ch_iter = iter([c for c in range(16) if c != 9] * 8)
    for lay in score.layers:
        drums = lay.id.startswith("drums.")
        ch = 9 if drums else next(ch_iter)
        name = lay.id.encode()
        evs: list[tuple[int, int, bytes]] = [(0, 0, b"\xff\x03" + _vlq(len(name)) + name)]
        if not drums:
            evs.append((0, 1, bytes([0xC0 | ch, GM_PROGRAM.get(lay.role, 0)])))
        for n in lay.notes:
            on, off = tm(n.t), tm(n.t + max(n.dur, 0.01))
            pitch = int(min(127, max(0, n.pitch)))
            vel = int(min(127, max(1, round(n.vel * 127))))
            evs.append((on, 3, bytes([0x90 | ch, pitch, vel])))
            evs.append((max(on + 1, off), 2, bytes([0x80 | ch, pitch, 0])))
        tracks.append(_track(evs))
    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), TPQ)
    with open(path, "wb") as fh:
        fh.write(header + b"".join(tracks))

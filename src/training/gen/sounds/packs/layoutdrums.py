"""Multi-microphone acoustic drum kits mixed down from their file layout.

The SFZ programs of these kits mix microphone layers with many CC-driven
faders, which a simple parser cannot reproduce. Instead each pack parses its
sample paths (piece / articulation / mic / velocity / round robin) and the
pipeline sums all microphones of one hit into a stereo one-shot (equal gains,
overhead L/R panned), keeping a few velocity layers and round robins.
Only the needed members are fetched from the release zip (HTTP Range).
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from gen.sounds import paths
from gen.sounds.packs.base import Item, Pack
from gen.sounds.remote_zip import extract_members, list_members

_GH = "https://github.com/sfzinstruments"


@dataclass(frozen=True)
class Hit:
    """One microphone file of one drum hit."""

    kit: str  # kit name inside the pack
    style: str
    role: str
    hit: str  # piece + articulation (identical across microphones)
    mic: str
    vel: int  # raw velocity index from the name (1 = softest)
    rr: int  # raw round robin (1-based)


def _vel_rr(stem: str) -> tuple[int, int]:
    """(velocity, round robin) from `_vlN` / `_vN` / `_dlN` and `_rrN` tags."""
    v = re.search(r"_(?:vl|v|dl)(\d+)", stem)
    r = re.search(r"_rr(\d+)", stem)
    return (int(v.group(1)) if v else 1, int(r.group(1)) if r else 1)


def _pan(mic: str) -> float:
    """Pan of a mono microphone channel from its name (ohl/ohr, _l/_r)."""
    m = mic.lower()
    if re.search(r"(ohl|_l$|left|^l$)", m):
        return -0.8
    if re.search(r"(ohr|_r$|right|^r$)", m):
        return 0.8
    return 0.0


class LayoutDrumPack(Pack):
    """Base: subclasses set `zip_url` and implement `parse(rel) -> Hit | None`."""

    zip_url = ""
    max_vel = 5  # velocity layers kept per hit (evenly spaced, loudest kept)
    max_rr = 2  # round robins kept per velocity layer

    def parse(self, rel: str) -> Hit | None:
        raise NotImplementedError

    def mic_gain(self, hit: Hit) -> float:
        """Linear gain of one microphone in the mixdown (0 = drop)."""
        return 1.0

    # ── Selection ───────────────────────────────────────────────────────────

    def _select(self, names: list[str]) -> dict[tuple, list[tuple[str, Hit]]]:
        """Group parsed files by (kit, hit, vel, rr) after thinning layers / rrs."""
        hits = [(n, h) for n in names if (h := self.parse(n)) is not None and self.mic_gain(h) > 0]
        vels: dict[tuple, set] = defaultdict(set)
        for _, h in hits:
            vels[(h.kit, h.hit)].add(h.vel)
        keep_vel = {}
        for k, vs in vels.items():
            vs = sorted(vs)
            if len(vs) > self.max_vel:  # evenly spaced, always incl. softest + loudest
                idx = [round(i * (len(vs) - 1) / (self.max_vel - 1)) for i in range(self.max_vel)]
                vs = [vs[i] for i in sorted(set(idx))]
            keep_vel[k] = {v: i for i, v in enumerate(vs)}
        groups: dict[tuple, list[tuple[str, Hit]]] = defaultdict(list)
        for n, h in hits:
            if h.vel in keep_vel[(h.kit, h.hit)] and h.rr <= self.max_rr:
                groups[(h.kit, h.hit, h.vel, h.rr)].append((n, h))
        return groups

    def _xdir(self, root: str | None) -> str:
        return os.path.join(paths.raw_dir(self.name, root), "x")

    def fetch(self, root: str | None = None) -> str:
        """Fetch only the microphone files of the selected hits."""
        names = [i.filename for i in list_members(self.zip_url) if not i.is_dir()]
        wanted = {n for g in self._select(names).values() for n, _ in g}
        print(f"[{self.name}] {len(wanted)} of {len(names)} files selected", flush=True)
        extract_members(self.zip_url, self._xdir(root), lambda n: n in wanted)
        # Remember the member list so `items` works offline.
        with open(os.path.join(paths.raw_dir(self.name, root), "members.txt"), "w") as fh:
            fh.write("\n".join(names))
        return paths.raw_dir(self.name, root)

    def items(self, raw: str) -> Iterable[Item]:
        """One mixed-down item per (kit, hit, velocity, round robin)."""
        with open(os.path.join(raw, "members.txt")) as fh:
            names = fh.read().split("\n")
        xdir = os.path.join(raw, "x")
        groups = self._select(names)
        layers: dict[tuple, list[int]] = defaultdict(list)
        for kit, hit, vel, _ in groups:
            layers[(kit, hit)].append(vel)
        for (kit, hit, vel, rr), members in sorted(groups.items()):
            h0 = members[0][1]
            vs = sorted(set(layers[(kit, hit)]))
            mix = [(os.path.join(xdir, n), None, self.mic_gain(h), _pan(h.mic)) for n, h in sorted(members)]
            if not all(os.path.exists(m[0]) for m in mix):
                continue
            slug = re.sub(r"[^a-z0-9]+", "-", hit.lower()).strip("-")
            yield Item(
                src=mix[0][0],
                id=f"{self.name}/{kit}/{slug}-v{vs.index(vel)}-rr{rr}",
                original_file=" + ".join(n for n, _ in sorted(members)),
                role=h0.role,
                kit=f"{self.name}:{kit}",
                style=h0.style,
                velocity_layer=vs.index(vel),
                n_velocity_layers=len(vs),
                round_robin=rr - 1,
                max_s=6.0 if h0.role in ("crash", "ride", "hat_open") else 3.0,
                mix=mix,
                tags=[f"mics:{len(mix)}", f"hit:{hit}"],
            )


class _KaroryferDrums(LayoutDrumPack):
    """Licence metadata shared by the Karoryfer kits (CC0)."""

    licence = "CC0-1.0"
    licence_url = "https://creativecommons.org/publicdomain/zero/1.0/"
    date_checked = "2026-12-19"

    @property
    def attribution(self) -> str:  # type: ignore[override]
        return f"{self.title} by Karoryfer Samples (karoryfer.com), CC0 1.0"


# ── Big Rusty Drums ─────────────────────────────────────────────────────────

_BR_ROLE = {
    ("kick_24", "kick"): "kick", ("kick_24_nodamp", "kick"): "kick",
    ("snare_14", "center"): "snare", ("snare_14", "edge"): "snare", ("snare_14", "rimshot"): "snare",
    ("snare_14", "tcenter"): "snare", ("snare_14", "trimshot"): "snare", ("snare_14", "pcenter"): "snare",
    ("snare_14", "sidestick"): "rim", ("snare_14", "tsidestick"): "rim",
    ("tom_14", "center"): "tom_high", ("tom_15", "center"): "tom_mid",
    ("tom_18", "center"): "tom_low", ("tom_22", "center"): "tom_low",
    ("hihat_14", "cl"): "hat_closed", ("hihat_14", "tc"): "hat_closed", ("hihat_14", "tc_s"): "hat_closed",
    ("hihat_14", "cl_s"): "hat_closed", ("hihat_14", "chik"): "hat_closed", ("hihat_14", "lc"): "hat_closed",
    ("hihat_14", "open"): "hat_open", ("hihat_14", "ho"): "hat_open", ("hihat_14", "qo"): "hat_open",
    ("crash_17", "cr"): "crash", ("crash_sizzle_17", "cr"): "crash", ("china_18", "cn"): "crash",
    ("ride_22", "rd"): "ride", ("ride_22", "bl"): "ride", ("ride_sizzle_19", "rd"): "ride",
    ("crash_sizzle_17", "rd"): "ride",
}


class BigRustyDrumsPack(_KaroryferDrums):
    name = "kar_bigrusty"
    title = "Karoryfer Big Rusty Drums"
    zip_url = f"{_GH}/karoryfer.big-rusty-drums/releases/download/v1.100/Big_Rusty_Drums_1100.zip"
    source_url = f"{_GH}/karoryfer.big-rusty-drums"
    use = "drums: acoustic rock kit (stick articulations, close + overhead mics mixed)"
    approx_size_mb = 620.0

    def parse(self, rel: str) -> Hit | None:
        p = rel.split("/")
        if len(p) != 5 or p[0] != "Samples" or not p[-1].endswith((".flac", ".wav")):
            return None
        role = _BR_ROLE.get((p[1], p[2]))
        if role is None:
            return None
        v, r = _vel_rr(p[-1])
        return Hit("bigrusty", "acoustic", role, f"{p[1]}_{p[2]}", p[3], v, r)


# ── Unruly Drums ────────────────────────────────────────────────────────────

_UN_ROLE = [
    (r"^kick_(clean|dirty|dirtiest)$", "kick"),
    (r"^s\d\d_(center|edge|rimshot)$", "snare"),
    (r"^s\d\d_sstick$", "rim"),
    (r"^s13_tom_clean$", "tom_high"), (r"^s14_tom_clean$", "tom_mid"), (r"^s22_tom_clean$", "tom_low"),
    (r"^hh_(closed|loose)_(tip|shank)$|^hh_footchik$", "hat_closed"),
    (r"^hh_(open|half)_(tip|shank)$", "hat_open"),
    (r"^cr_edge$", "crash"),
    (r"^ride_(bow|bell|edge)$", "ride"),
    (r"^woodblock_(hi|lo)$", "perc"),
]


class UnrulyDrumsPack(_KaroryferDrums):
    name = "kar_unruly"
    title = "Karoryfer Unruly Drums"
    zip_url = f"{_GH}/karoryfer.unruly-drums/releases/download/v1.100/Unruly_Drums_1100.zip"
    source_url = f"{_GH}/karoryfer.unruly-drums"
    use = "drums: acoustic kit, every drum with snare wires (close + overhead mics mixed)"
    approx_size_mb = 676.0

    def parse(self, rel: str) -> Hit | None:
        p = rel.split("/")
        if len(p) != 5 or p[0] != "Samples" or not p[-1].endswith((".flac", ".wav")):
            return None
        stem = p[-1].rsplit(".", 1)[0]
        base = re.sub(r"_(vl|rr)\d+", "", stem)
        role = next((role for rx, role in _UN_ROLE if re.search(rx, base)), None)
        if role is None:
            return None
        v, r = _vel_rr(stem)
        return Hit("unruly", "acoustic", role, base, p[2], v, r)


# ── Swirly Drums ────────────────────────────────────────────────────────────

_SW_ROLE = {
    "hat_closed": "hat_closed", "hat_tight": "hat_closed", "hat_foot": "hat_closed",
    "hat_open": "hat_open", "hat_half": "hat_open", "hat_quarter": "hat_open",
    "snare_main": "snare", "snare_edge": "snare", "kick_buzz": "kick", "marching_kick": "kick",
    "tom_vhi": "tom_high", "tom_mhi": "tom_high", "tom_xmed": "tom_mid", "tom_mlow": "tom_mid",
    "tom_floor": "tom_low", "crash": "crash", "china": "crash", "splash": "crash", "ride": "ride",
    "cowbell": "perc", "hbongo": "perc", "lbongo": "perc", "darbouka": "perc", "djembe": "perc",
    "cajon_kick": "perc",
}


class SwirlyDrumsPack(_KaroryferDrums):
    name = "kar_swirly"
    title = "Karoryfer Swirly Drums"
    zip_url = f"{_GH}/karoryfer.swirly-drums/releases/download/v1.104/Swirly.Drums_1104.zip"
    source_url = f"{_GH}/karoryfer.swirly-drums"
    use = "drums: acoustic punk/indie kit + hand percussion (dry close mics mixed)"
    approx_size_mb = 869.0

    def parse(self, rel: str) -> Hit | None:
        p = rel.split("/")
        # Dry samples only: Samples/<piece>/<file> (wet / wetter = room versions).
        if len(p) != 3 or p[0] != "Samples" or not p[-1].endswith((".flac", ".wav")):
            return None
        role = _SW_ROLE.get(p[1])
        if role is None:
            return None
        stem = p[-1].rsplit(".", 1)[0]
        m = re.search(r"_(front|rear|btm|top|beater|reso)$", stem)
        mic = m.group(1) if m else "main"
        v, r = _vel_rr(stem)
        return Hit("swirly", "acoustic", role, p[1], mic, v, r)


# ── Virtuosity Drums ────────────────────────────────────────────────────────

_VI_ROLE = [
    (r"^kick_(snoff|snon)$", "kick"),
    (r"^snare_(center|offcenter|rimshot|stickshot1)$", "snare"),
    (r"^snare_crossstick$", "rim"),
    (r"^htom_center$", "tom_high"), (r"^ltom_center$", "tom_low"),
    (r"^hh_(closed|pedal)$", "hat_closed"), (r"^hh_(open|half|34)$", "hat_open"),
    (r"^crash_crash$|^flatride_crash$", "crash"),
    (r"^ride_(ride|bell)$|^flatride_ride$", "ride"),
]
_VI_PERC = {
    "tambourine": "tambourine", "shaker": "shaker", "cabasa": "shaker", "agogo": "perc", "bongoh": "perc",
    "bongol": "perc", "claves": "perc", "conga": "perc", "cowbell": "perc", "tumba": "perc",
    "triangle": "perc", "woodblock": "perc", "timbales": "perc",
}


class VirtuosityDrumsPack(LayoutDrumPack):
    """Two kits: 'virtuosity' (all clean mics) and 'virtuosity-lofi' (lo-fi mic only)."""

    name = "virtuosity"
    title = "Virtuosity Drums (Versilian Studios + Karoryfer)"
    zip_url = f"{_GH}/virtuosity_drums/releases/download/v0.925/Virtuosity_Drums_v0.925.zip"
    source_url = f"{_GH}/virtuosity_drums"
    licence = "CC0-1.0"
    licence_url = "https://creativecommons.org/publicdomain/zero/1.0/"
    attribution = "Virtuosity Drums by Versilian Studios and Karoryfer Samples, CC0 1.0"
    date_checked = "2026-12-19"
    use = "drums: acoustic jazz kit (6 mics mixed) + a lo-fi mic kit + hand percussion"
    approx_size_mb = 1227.0
    max_vel = 4

    def parse(self, rel: str) -> Hit | None:
        p = rel.split("/")
        if p[0] != "Samples" or not p[-1].endswith((".flac", ".wav")):
            return None
        stem = p[-1].rsplit(".", 1)[0]
        v, r = _vel_rr(stem)
        if len(p) == 5 and p[1] == "perc":  # Samples/perc/<mic>/<piece>/<file>
            role = _VI_PERC.get(p[3])
            if role is None or re.search(r"(Rub|Fast|Med|Roll|Stroke)", stem):
                return None
            base = re.sub(r"_(v|vl|rr)\d+|_(Close|Mid|Overhead|Far)$", "", stem)
            return Hit("virtuosity", "acoustic", role, f"perc_{base}", p[2], v, r)
        if len(p) != 4:
            return None
        mic = p[1]
        base = re.sub(r"_(vl|rr)\d+", "", stem)[len(mic) + 1 :]  # strip "<mic>_" prefix
        role = next((role for rx, role in _VI_ROLE if re.search(rx, base)), None)
        if role is None:
            return None
        if mic == "lofi":
            return Hit("virtuosity-lofi", "lofi", role, base, mic, v, r)
        return Hit("virtuosity", "acoustic", role, base, mic, v, r)


# ── Gogodze Phu vol II ──────────────────────────────────────────────────────

_GO_ROLE = {
    "ks": "kick", "sc": "snare", "se": "snare", "ss": "rim", "hc": "hat_closed", "ht": "hat_closed",
    "hf": "hat_closed", "ho": "hat_open", "hl": "hat_open", "hh": "hat_open",
    "th": "tom_high", "tm": "tom_mid", "tl": "tom_low",
}


class GogodzePhu2Pack(_KaroryferDrums):
    """Two kits: 'gogodze2' (clean mics) and 'gogodze2-retro' (retro mic only)."""

    name = "kar_gogodze2"
    title = "Karoryfer Gogodze Phu Vol II"
    zip_url = f"{_GH}/karoryfer.gogodze-phu-vol-ii/releases/download/v1.001/Karoryfer_Gogodze_Phu_vol_II.v1.001.zip"
    source_url = f"{_GH}/karoryfer.gogodze-phu-vol-ii"
    use = "drums: small kit, clean mix + lo-fi 'retro' mic kit"
    approx_size_mb = 140.0

    def parse(self, rel: str) -> Hit | None:
        p = rel.split("/")
        if len(p) != 4 or p[1] != "Samples" or not p[-1].endswith((".flac", ".wav")):
            return None
        stem = p[-1].rsplit(".", 1)[0]
        base = re.sub(r"_(vl|v|rr|dl)\d+", "", stem)
        role = _GO_ROLE.get(base)
        if role is None:
            return None
        v, r = _vel_rr(stem)
        mic = p[2]
        if mic == "retro_mic":
            return Hit("gogodze2-retro", "lofi", role, base, mic, v, r)
        if mic == "wndw_mic":
            return None  # distant window mic: leave it out of the clean mix
        return Hit("gogodze2", "acoustic", role, base, mic, v, r)

"""Generic pack for SFZ libraries distributed as one zip (GitHub releases).

Two-stage selective fetch over HTTP Range (see `remote_zip`): first the
small text files (.sfz and includes), then only the samples referenced by
the chosen SFZ files. Regions are filtered to what plays by default
(attack trigger, default key-switch, CC conditions met at their default
values, first of layered mic regions) and turned into pitched zones
(instrument per SFZ file) or drum hits (role from names / GM key).
"""

from __future__ import annotations

import fnmatch
import os
import re
from dataclasses import dataclass
from typing import Iterable

from gen.sounds import paths
from gen.sounds.classify import role_from_name
from gen.sounds.packs.base import Item, Pack
from gen.sounds.packs.sfz import parse_sfz
from gen.sounds.packs.util import slug
from gen.sounds.remote_zip import extract_members

# General MIDI percussion keys -> drum roles (fallback when names do not tell).
GM_DRUMS = {
    35: "kick", 36: "kick", 37: "rim", 38: "snare", 39: "clap", 40: "snare",
    41: "tom_low", 43: "tom_low", 45: "tom_mid", 47: "tom_mid", 48: "tom_high", 50: "tom_high",
    42: "hat_closed", 44: "hat_closed", 46: "hat_open", 49: "crash", 52: "crash", 55: "crash",
    57: "crash", 51: "ride", 53: "ride", 59: "ride", 54: "tambourine", 56: "perc", 69: "shaker",
    70: "shaker", 60: "perc", 61: "perc", 62: "perc", 63: "perc", 64: "perc", 75: "perc", 76: "perc", 77: "perc",
}
_TEXT_EXT = (".sfz", ".sfzh", ".inc", ".txt", ".md")


@dataclass
class SfzSpec:
    """One SFZ file to use: glob inside the zip and how to interpret it."""

    glob: str  # fnmatch pattern of the .sfz path inside the zip
    family: str | None = None  # pitched family; None = drum kit
    style: str = "acoustic"
    name: str | None = None  # instrument / kit name (default: SFZ file stem)
    max_s: float = 6.0
    mono: bool = False
    max_rr: int = 2  # keep at most this many round robins per zone (download size)
    mix_layers: bool = False  # drums: sum layered (multi-mic) regions instead of keeping the first
    # Sample paths matching this regex are skipped (noises, releases, fx).
    exclude: str = r"(?i)(noise|scrape|release|/rel/|_rel[_.]|/fx/|fingering|squeak|slide|fret|buzz|harm)"


class SfzZipPack(Pack):
    """Pack from one zip with SFZ mappings; subclasses set `zip_url` and `specs`."""

    zip_url = ""
    specs: list[SfzSpec] = []

    # ── Fetch ───────────────────────────────────────────────────────────────

    def _xdir(self, root: str | None) -> str:
        return os.path.join(paths.raw_dir(self.name, root), "x")

    def _chosen_sfz(self, xdir: str) -> list[tuple[str, SfzSpec]]:
        """(absolute .sfz path, spec) for every SFZ file matched by a spec."""
        out = []
        for dp, _, fns in os.walk(xdir):
            for fn in fns:
                rel = os.path.relpath(os.path.join(dp, fn), xdir)
                for spec in self.specs:
                    if fn.lower().endswith(".sfz") and fnmatch.fnmatch(rel, spec.glob):
                        out.append((os.path.join(dp, fn), spec))
                        break
        return sorted(out, key=lambda t: t[0])

    def fetch(self, root: str | None = None) -> str:
        """Stage 1: text files; stage 2: samples used by the chosen SFZ regions."""
        xdir = self._xdir(root)
        self._fetch_files(xdir, lambda n: n.lower().endswith(_TEXT_EXT))
        needed = set()
        for sfz, spec in self._chosen_sfz(xdir):
            for r in self.regions(sfz, spec):
                needed.add(os.path.relpath(r["sample_path"], xdir).replace(os.sep, "/"))
        print(f"[{self.name}] {len(needed)} samples referenced", flush=True)
        self._fetch_files(xdir, lambda n: os.path.normpath(n).replace(os.sep, "/") in needed)
        return paths.raw_dir(self.name, root)

    def _fetch_files(self, xdir: str, want) -> None:
        """Fetch the wanted archive members into `xdir` (override per source type)."""
        extract_members(self.zip_url, xdir, want)

    # ── Region selection ────────────────────────────────────────────────────

    def regions(self, sfz: str, spec: SfzSpec | None = None) -> list[dict]:
        """Regions that sound by default, one per (key, velocity, rr) slot."""
        regs = parse_sfz(sfz)
        if spec is not None and spec.exclude:
            regs = [r for r in regs if not re.search(spec.exclude, r["sample"].replace("\\", "/"))]
        sw_default = next((r.get("sw_default") for r in regs if r.get("sw_default")), None)
        out, seen = [], set()
        for r in regs:
            if r["trigger"] != "attack" or not _cc_default_ok(r):
                continue
            if sw_default is not None and r.get("sw_last") not in (None, sw_default):
                continue
            slot = (r["keycenter"], r["lokey"], r["lovel"], r["hivel"], r["seq"], r.get("lorand"))
            if slot in seen or r["sample_path"] in {o["sample_path"] for o in out[-64:]}:
                continue  # layered mic / duplicate region: first one wins
            seen.add(slot)
            out.append(r)
        if spec is not None and spec.max_rr:
            out = [r for r in out if _rr_index(r, out) < spec.max_rr]
        return out

    # ── Items ───────────────────────────────────────────────────────────────

    def items(self, raw: str) -> Iterable[Item]:
        """Pitched zones or drum hits for every chosen SFZ file."""
        xdir = os.path.join(raw, "x")
        for sfz, spec in self._chosen_sfz(xdir):
            regs = [r for r in self.regions(sfz, spec) if os.path.exists(r["sample_path"])]
            name = spec.name or os.path.splitext(os.path.basename(sfz))[0]
            if spec.family:
                yield from self._pitched(regs, spec, name, xdir)
            else:
                yield from self._drums(regs, spec, name, xdir)

    def _pitched(self, regs: list[dict], spec: SfzSpec, name: str, xdir: str) -> Iterable[Item]:
        """Zones of one pitched instrument (dense velocity layers, rr index)."""
        inst = f"{self.name}/{slug(name)}"
        vels = sorted({(r["lovel"], r["hivel"]) for r in regs})
        layer = {v: i for i, v in enumerate(vels)}
        used = set()
        for r in regs:
            if r["keycenter"] is None:
                continue
            rr = _rr_index(r, regs)
            key = (r["keycenter"], layer[(r["lovel"], r["hivel"])], rr)
            if key in used or r["sample_path"] in used:
                continue
            used.update((key, r["sample_path"]))
            rel = os.path.relpath(r["sample_path"], xdir)
            yield Item(
                src=r["sample_path"],
                id=f"{inst}/{r['keycenter']:03d}-v{key[1]}-rr{rr}",
                original_file=rel,
                role="pitched",
                style=spec.style,
                family=spec.family,
                instrument=inst,
                pitch_midi=int(r["keycenter"]),
                velocity_layer=key[1],
                n_velocity_layers=len(vels),
                round_robin=rr,
                max_s=spec.max_s,
                mono=spec.mono,
                tags=[f"tune:{r['tune']}"] if r.get("tune") not in (None, "0") else [],
            )

    def _drums(self, regs: list[dict], spec: SfzSpec, name: str, xdir: str) -> Iterable[Item]:
        """Hits of one drum kit; role from sample name, then GM key."""
        kit = f"{self.name}:{slug(name)}"
        used = set()
        for r in regs:
            if r["sample_path"] in used:
                continue
            used.add(r["sample_path"])
            rel = os.path.relpath(r["sample_path"], xdir)
            role = self.drum_role(rel, r)
            if role is None:
                continue
            stem = slug(os.path.splitext(rel)[0])
            yield Item(
                src=r["sample_path"],
                id=f"{self.name}/{slug(name)}/{stem}",
                original_file=rel,
                role=role,
                kit=kit,
                style=spec.style,
                velocity_layer=None,
                max_s=spec.max_s if role in ("crash", "ride", "hat_open") else min(spec.max_s, 3.0),
                mono=spec.mono,
                tags=[f"sfz_key:{r['lokey']}"],
            )

    def drum_role(self, rel: str, region: dict) -> str | None:
        """Role of a drum sample (override for pack-specific names)."""
        return role_from_name(rel) or GM_DRUMS.get(region["lokey"] if region["lokey"] is not None else -1)


def _cc_default_ok(r: dict) -> bool:
    """True when every locc/hicc condition holds at CC value 0 (the default)."""
    for k, v in r.items():
        m = re.fullmatch(r"(lo|hi)cc(\d+)", k)
        if not m:
            continue
        try:
            val = float(v)
        except ValueError:
            continue
        if (m.group(1) == "lo" and val > 0) or (m.group(1) == "hi" and val < 0):
            return False
    return True


def _rr_index(r: dict, regs: list[dict]) -> int:
    """Round-robin index: rank of (seq_position, lorand) among regions of the same zone."""

    def order(o: dict) -> tuple[int, float]:
        return (o["seq"], float(o.get("lorand") or 0))

    same = sorted({order(o) for o in regs if (o["keycenter"], o["lovel"], o["hivel"]) == (r["keycenter"], r["lovel"], r["hivel"])})
    return same.index(order(r))


class SfzArchivePack(SfzZipPack):
    """SFZ library shipped as an archive that is downloaded whole (7z / tar / zip
    without Range support); `downloads` lists the archives, specs glob below raw/x/."""

    def fetch(self, root: str | None = None) -> str:
        return Pack.fetch(self, root)

"""Which archive.org proposals (archive_scan.py) are used -> archive_items.json (what to download, song by song).

An item is only taken when it is on the allow-list below: the uploader is the artist or their label, or the artist is
known to have released these files under a Creative Commons licence. Uploads of commercial multitracks with a made-up
licence (Bee Gees, Jackson 5, Rod Stewart, Phoenix, Jungle, Mike Oldfield, Reel Big Fish, Studio 100, ...) are not.
MASTER DOGEN and Eric Snydr offer stems that look machine-made (residue instead of silence in the
cymbal stem; the file names of an AI generator's stem export), so they prove nothing. Baker Beltz' kit keeps most parts only as group files. Trifonic's multitracks are cut into song sections.
Owen Earl's album (each part twice, clean and dirty, songs mixed up in one folder) and Anti-Pop Consortium's kit (song parts) do
not add up to songs. Live desk recordings with bleed between all microphones (Open Media Foundation, RMLL) are left out as well.

Usage (repo root): $PY src/training/gen/multitrack/archive_pick.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import collections
import json
import re
from pathlib import Path

from gen.multitrack.common import RAW, write_json
from gen.multitrack.names import is_stem

META = RAW / "archive" / "_meta"
ITEMS = Path(__file__).parent / "archive_items.json"

# (item id pattern, artist, genre, why the licence is believed)
ALLOW = (
    (r"^Cosmoose_", "Cosmoose", "Electronic pop / trap", "own uploads"),
    (r"^NineInchNails", "Nine Inch Nails", "Industrial / ambient", "both albums were released by the band under CC BY-NC-SA; upload by a fan"),
    (r"^jonsewi", "Jon Sewi", "Electronica", "own upload"),
    (r"^Pinkle-", "Pinkle", "Indie electronic", "upload by the label aaahh records"),
    (r"^TheseAnimals-", "These Animals", "Indie dance", "upload by the label aaahh records"),
    (r"^TendingToHuey", "Tending to Huey", "Indie", "upload by the label djummi records"),
    (r"^(switchin-it-up|mango-maracuja)", "EinBaer", "Hyperpop / EDM", "own uploads"),
    (r"^yarn001stems", "Zimbra Sound", "Bass music", "upload by the netlabel yarn"),
    (r"^yarn003stems", "Terrorrythmus", "Bass music", "upload by the netlabel yarn"),
    (r"^yarn004stems", "Turning Torso", "Bass music", "upload by the netlabel yarn"),
    (r"^Extrapedestrian", "Extrapedestrian", "Synth rock", "own upload"),
    (r"^grayson-may", "Grayson May", "Pop", "own uploads"),
    (r"^overclock-stems", "Overclock", "Techno / acid", "own upload"),
    (r"^freeharmonics_stems", "The Freeharmonic Orchestra", "Electronic / experimental", "own upload"),
    (r"^we-are-not-sick", "We Are Not Sick", "Electronica", "own upload"),
    (r"^(hq-rock-kit|mirageorquantum|OutofControl-Stems|DullJungleB|BAuSSea|somewhereintheice)", "Arteshtorm", "Electronic", "own uploads"),
    (r"^(traumdeutung-saw|above-bellow)", "Nyanakaru", "Hard dance", "own uploads"),
    (r"^TheSkyalgiers", "Lunarin", "Rock", "own upload"),
    (r"^hougyo-stems", "Iron Curtain", "Electronic", "own upload"),
    (r"^dream-stems-nt", "NtGm 889", "Electronic", "own upload"),
    (r"^(a_secret_life_stems|help_me_somebody_stems)", "Brian Eno & David Byrne", "Art rock / sampling", "stems released by the artists under CC BY-NC-SA for remixing; upload by a fan"),
    (r"^LudumDare31RobertDelNaja", "Robert del Naja", "Electronic", "stems released for the Ludum Dare game jam"),
    (r"^stems-together-138", "Hadigänn", "Trance", "own upload"),
    (r"^imeverywherestems", "TeknoAXE", "EDM", "own upload"),
    (r"^(spin-scissor|trixiepart1)", "SpinScissor", "Bass music", "own uploads"),
    (r"^Smeefer", "Smeefer", "Hip-hop", "upload by the label"),
    (r"^bangcorrupt", "Bang Corrupt", "Techno", "own uploads"),
    (r"^PhatKoknoz", "Phat Koknoz", "Breaks", "own upload"),
    (r"^LDQT-STEMS", "Van Klimen", "Electronic", "own upload"),
    (r"^situestas", "Lorian", "Pop", "own upload"),
    (r"^cuando-el-dia", "Cuando El Dia Termine", "Pop", "own upload"),
    (r"^pandacd-156", "Casey LaLonde", "Indie", "own release"),
    (r"^G4V0-", "G4V0", "Electronic", "own upload"),
    (r"^ByYourSide", "Konstantin CFR", "House", "own upload"),
    (r"^Vwt-", "VWT", "Speedcore / industrial", "own uploads"),
    (r"(?i)myfreemickey|^takeCareOfEachother$|^trance_201606$", "MyFreeMickey", "Dance / electronic", "own uploads"),
    (r"^Mr_Joe-remix", "Monsieur Cortez", "Dance", "own upload"),
    (r"^CHRIS-EVANS_Make", "Hadigänn", "Trance", "own upload"),
    (r"^YallahFingah", "Yallah Fingah", "Dance", "remix contest pack of the label"),
    (r"^AddFlagwavers", "Add", "Rock", "own remix pack"),
    (r"^living-room-floor-mike-vasas-full", "Mike Vasas", "Singer/Songwriter", "own upload"),
    (r"^(FredyV_NotAlone_stems)", "Fredy V", "Soul / pop", "stems of the Open Multitrack Testbed"),
    (r"^(RedToBlue_stems)", "Broken Crank", "Rock", "stems of the Open Multitrack Testbed"),
)
SAW_ITEM = "GateBass"  # every item of the same uploader is a song of Stellar Art Wars (stems + mix as mp3)
SAW_MAX = 50  # one producer must not dominate the set
OWN_WAV = (r"Multitracks?$|multitracks?$", "Andrew Kay", "Electronic / synth rock", "own uploads", "FinishingTouchesMultitracks")
MIX = re.compile(r"(^|[^a-z])(mix(down|ed)?|master(ed)?( section)?|full( song| mix)?|2[ -]?track)([^a-z]|$)", re.I)
NOT_MIX = re.compile(r"instrum|vocal|vox|bus|acap|drum|guit|no ", re.I)
MAX_GB = 44.0


def licence(url: str) -> str:
    """"http://creativecommons.org/licenses/by-nc/4.0/" -> "CC BY-NC 4.0"."""
    m = re.search(r"licenses/([a-z-]+)/(\d\.\d)", url or "")
    return f"CC {m[1].upper()} {m[2]}" if m else "?"


def meta(item: str) -> dict:
    """Cached archive.org metadata."""
    return json.loads((META / f"{item}.json").read_text())


def split_titles(files: list[dict]) -> dict[str, list[dict]]:
    """Files of equal length in one folder -> title: files; several songs share a folder when their names have
    different prefixes ("Baby Babble - 85bpm - Bass.mp3")."""
    def prefix(n: str) -> str:
        b = os.path.splitext(os.path.basename(n))[0]
        cut = re.split(r"\s+-\s+(?=[^-]*$)|[ _]*stems?\s*\d", b, maxsplit=1, flags=re.I)
        return cut[0].strip() if len(cut) > 1 else ""

    by = collections.defaultdict(list)
    for f in files:
        by[prefix(f["name"])].append(f)
    if len(by) > 1 and all(len(v) >= 4 for v in by.values()):
        return dict(by)
    return {"": files}


def by_title(songs: list[dict]) -> list[dict]:
    """Files named "<title> - <n>bpm - <stem>" are grouped by their title instead of by length (several songs of an
    album are about equally long); the stems of a song start together but may end up to 15 % apart."""
    files = [f for s in songs for f in s["files"]]
    named = [(re.match(r"(.+?) - \d+ ?bpm - ", os.path.basename(f["name"]), re.I), f) for f in files]
    if not files or sum(m is not None for m, _ in named) < 0.9 * len(files):
        return songs
    out = collections.defaultdict(list)
    for m, f in named:
        if m:
            out[m[1]].append(f)
    res = []
    for title, fs in out.items():
        top = max(f["len"] for f in fs)
        fs = [f for f in fs if f["len"] > 0.85 * top]
        if len(fs) >= 4:
            res.append({"kind": "loose", "len": top, "files": fs, "title": title})
    return res


def main() -> int:
    """CLI entry point."""
    cand = json.loads((RAW / "archive" / "candidates.json").read_text())
    saw = meta(SAW_ITEM)["metadata"].get("uploader")
    kay = meta(OWN_WAV[4])["metadata"].get("uploader") if (META / f"{OWN_WAV[4]}.json").exists() else None
    out, left, n_saw, seen_titles = {}, [], 0, set()
    for item, r in sorted(cand.items()):
        m = meta(item)
        up = m["metadata"].get("uploader")
        hit = next(((a, g, why) for pat, a, g, why in ALLOW if re.search(pat, item)), None)
        if hit is None and up == saw and n_saw < SAW_MAX and any(len(s["files"]) >= 5 for s in r["songs"]):
            hit, n_saw = ("Stellar Art Wars", "Electronic / hip-hop / funk", "own uploads (ccMixter artist)"), n_saw + 1
        if hit is None and kay and up == kay and re.search(OWN_WAV[0], item):
            hit = OWN_WAV[1:4]
        if hit is None:
            left.append(item)
            continue
        md5 = {f["name"]: (f.get("md5"), int(f.get("size", 0))) for f in m["files"]}
        spec = {"artist": hit[0], "genre": hit[1], "licence": licence(r["licence"]), "why": hit[2], "title": r["title"], "files": [], "songs": []}
        archives = [s["zip"] for s in r["songs"] if s["kind"] == "zip"] + r["other"]
        loose = [s for s in r["songs"] if s["kind"] == "loose"]
        if item.startswith("NineInchNailsGhosts"):
            archives = [a for a in archives if a.endswith(".zip")]  # the same songs are there as .7z, too
        if hit[0] in ("Fredy V", "Broken Crank"):  # several mixes of one song: only mix A
            loose = [{**s, "files": [f for f in s["files"] if re.search(r"(^|/)A_(?!dry|wet)", f["name"])]} for s in loose]
        loose = by_title(loose)
        for s in loose:
            for title, fs in ({s["title"]: s["files"]} if "title" in s else split_titles(s["files"])).items():
                # originals that are big have an mp3 made by archive.org: a tenth of the size, same time line for all stems
                pick = [f["mp3"] if f.get("mp3") and f["name"].lower().endswith((".wav", ".aif", ".aiff", ".flac")) else f["name"] for f in fs]
                stems = [p for p in pick if is_stem(p)]
                mixes = [p for p in pick if MIX.search(os.path.basename(p)) and not NOT_MIX.search(os.path.basename(p))]
                title = title or (r["title"] if len(loose) == 1 else f"{r['title']} ({s['len']:.0f} s)")
                key = (hit[0], title)
                if len(stems) < 3 or key in seen_titles:
                    continue
                seen_titles.add(key)
                mix = min(mixes, key=len) if mixes else None
                spec["songs"].append({"title": title, "stems": stems, "mix": mix})
                spec["files"] += [{"name": p, "md5": md5.get(p, (None, 0))[0], "size": md5.get(p, (None, 0))[1]} for p in stems + ([mix] if mix else [])]
        if archives and not spec["songs"]:
            spec["files"] = [{"name": a, "md5": md5[a][0], "size": md5[a][1], "unpack": True} for a in archives]
        if spec["files"]:
            out[item] = spec
    total = sum(f["size"] for s in out.values() for f in s["files"]) / 1e9
    print(f"[pick] {len(out)} items, {sum(max(len(s['songs']), sum(bool(f.get('unpack')) for f in s['files'])) for s in out.values())} songs, {total:.1f} GB; not used: {len(left)}")
    by = collections.defaultdict(lambda: [0, 0.0, set()])
    for s in out.values():
        b = by[s["artist"]]
        b[0] += max(len(s["songs"]), len([f for f in s["files"] if f.get("unpack")])); b[1] += sum(f["size"] for f in s["files"]) / 1e9; b[2].add(s["licence"])  # noqa: E702
    for a, (n, gb, lic) in sorted(by.items(), key=lambda x: -x[1][1]):
        print(f"   {a:28s} {n:3d} songs {gb:5.1f} GB  {', '.join(sorted(lic))}")
    if total > MAX_GB:
        print(f"[pick] more than {MAX_GB} GB: fetch.py stops at its limit, biggest items last")
    write_json(ITEMS, dict(sorted(out.items(), key=lambda kv: sum(f["size"] for f in kv[1]["files"]))))
    write_json(RAW / "archive" / "not_used.json", left)
    return 0


if __name__ == "__main__":
    sys.exit(main())

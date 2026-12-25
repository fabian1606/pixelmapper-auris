"""One list of all downloaded songs -> catalog.json: stems (id, group, files), mix, artist, genre, licence.

Song entry: {"id", "source", "artist", "title", "genre", "licence", "url", "stems": [{"id", "group", "paths"}],
             "mix": path or null (null = the sum of the stems is the mix)}; paths are relative to raw/.

Usage (repo root): $PY src/training/gen/multitrack/catalog.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import collections
import csv
import json
import re
from pathlib import Path

import soundfile as sf

from gen.multitrack.archive_pick import ITEMS, MIX, NOT_MIX
from gen.multitrack.common import CATALOG, RAW, slug, write_json
from gen.multitrack.names import group_of, is_stem, pair_sides

SA4 = "CC BY-NC-SA 4.0"
MIN_S = 60.0  # shortest song
AUDIO = (".wav", ".flac", ".mp3", ".aif", ".aiff", ".ogg")


def rel(p: Path) -> str:
    """Path relative to raw/."""
    return str(p.relative_to(RAW))


def short_names(files: list[Path]) -> dict[Path, str]:
    """File -> its name without the part all names share (song title, artist), which says nothing about the
    instrument and may even look like a mix ("MASTER DOGEN - ... - Kick.wav")."""
    base = os.path.commonprefix([f.name for f in files]) if len(files) > 2 else ""
    base = base[: len(base) - len(re.search(r"[A-Za-z0-9]*$", base)[0])]  # never cut inside a word
    return {f: f.name[len(base) :] for f in files}


def stems_from(files: list[Path]) -> list[dict]:
    """Audio files -> stem entries (mixes and busses left out, left / right joined)."""
    short = {f: n for f, n in short_names(files).items() if is_stem(n)}
    by_name = {n: rel(f) for f, n in short.items()}
    if len(by_name) < len(short):  # equal names in several folders
        by_name = {f"{f.parent.name} {n}": rel(f) for f, n in short.items()}
    out, used = [], set()
    for sid, names in pair_sides(list(by_name)).items():
        i = slug(sid) or "part"
        while i in used:
            i += "-2"
        used.add(i)
        out.append({"id": i, "group": group_of(names[0]), "paths": [by_name[n] for n in names]})
    return out


def musdb() -> list[dict]:
    """The Creative Commons part of MUSDB18-HQ: four stems per song, the mix is their sum."""
    rows = {r["Track Name"]: r for r in csv.DictReader(open(RAW / "musdb_tracklist.csv", newline=""))}
    out = []
    for d in sorted((RAW / "musdb").glob("*/*/")):
        fs = [d / f"{s}.wav" for s in ("drums", "bass", "other", "vocals")]
        r = rows.get(d.name)
        if r and all(f.exists() for f in fs):
            artist, title = d.name.split(" - ", 1)
            artist = re.sub(r" \(.*\)$", "", artist)  # "The Easton Ellises (Baumi)" is the same band: one side of the split
            out.append({"id": "musdb-" + slug(d.name), "source": "musdb", "artist": artist, "title": title, "genre": r["Genre"],
                        "licence": SA4 if r["Source"] == "MedleyDB" else "CC BY-NC-SA 3.0", "url": "https://zenodo.org/records/3338373",
                        "stems": [{"id": f.stem, "group": f.stem, "paths": [rel(f)]} for f in fs], "mix": None})
    return out


def albumdb() -> list[dict]:
    """AlbumDB: ten songs of one indie-rock album, 13-35 stems each, released stereo masters."""
    masters = {f.name.split(" - ")[0]: f for f in (RAW / "albumdb" / "masters_stereo").glob("*.wav")}
    out = []
    for d in sorted((RAW / "albumdb" / "stems_mixed").glob("*/")):
        num, title = d.name.split(" ", 1)
        fs = sorted(d.glob("*.wav"))
        if num in masters and len(fs) >= 10 and not list(d.glob("*.part")):
            out.append({"id": "albumdb-" + slug(d.name), "source": "albumdb", "artist": "Tom McKenzie", "title": title, "genre": "Indie rock",
                        "licence": "CC BY 4.0", "url": "https://zenodo.org/records/19683001", "stems": stems_from(fs), "mix": rel(masters[num])})
    return out


def mshoxx() -> list[dict]:
    """mshoxxDB: 18 electronic pieces of one producer, stems named by role."""
    meta = {r["title"]: r for r in csv.DictReader(open(RAW / "mshoxx" / "metadata.csv", newline=""))}
    out = []
    for d in sorted((RAW / "mshoxx").glob("*/")):
        title = d.name.rsplit("_v", 1)[0]
        mix = d / f"{d.name}.flac"
        fs = [f for f in sorted(d.glob("*.flac")) if f != mix]
        if title not in meta or not mix.exists() or not fs:
            continue
        stems = [{"id": slug(f.stem[len(d.name) + 1 :]), "group": group_of(f.stem[len(d.name) + 1 :]), "paths": [rel(f)]} for f in fs]
        out.append({"id": "mshoxx-" + slug(title), "source": "mshoxx", "artist": "mshoxx", "title": title.replace("_", " "), "genre": "Electronic / " + meta[title]["genres"],
                    "licence": SA4, "url": "https://zenodo.org/records/19599752", "stems": stems, "mix": rel(mix)})
    return out


def jazzsamba() -> list[dict]:
    """JazzSAMBA, preferred takes: each instrument recorded alone."""
    out = []
    for d in sorted((RAW / "jazzsamba" / "async" / "songs").glob("*/preferred")):
        fs = [f for f in sorted(d.glob("*.flac")) if f.name != "mixture.flac"]
        if (d / "mixture.flac").exists() and len(fs) >= 3:
            # The same few musicians play everything: one "artist", so that they never sit on both sides of the split.
            out.append({"id": "jazz-" + slug(d.parent.name), "source": "jazzsamba", "artist": "JazzSAMBA band", "title": d.parent.name[3:].replace("_", " "),
                        "genre": "Jazz", "licence": SA4, "url": "https://zenodo.org/records/24626406", "stems": stems_from(fs), "mix": rel(d / "mixture.flac")})
    return out


def seconds(p: Path) -> float:
    """Length of an audio file, 0 when it cannot be read."""
    try:
        i = sf.info(str(p))
        return i.frames / i.samplerate
    except Exception:  # noqa: BLE001 - broken or unknown file
        return 0.0


def is_voice_folder(d: Path) -> bool:
    """"Vocals", "VOCES", "vox" ...: the voices of a song whose instruments lie next to or above this folder."""
    return re.search(r"vo(x|c|ice|z)", d.name, re.I) is not None


def unpacked_songs(root: Path, by_code: bool = False) -> list[tuple[str, list[Path], Path | None]]:
    """(title, stems, mix) of every song in an unpacked archive: per folder the files that share the most common
    length (stems of one bounce end together; loops and one-shots are shorter). `by_code`: the songs are not folders
    but codes at the start of the file names ("DT3- Bass.wav")."""
    out = []
    folders: dict[Path, list[Path]] = collections.defaultdict(list)
    for f in sorted(root.rglob("*")):
        if f.suffix.lower() in AUDIO and "__MACOSX" not in f.parts and not f.name.startswith("._"):
            code = re.match(r"([A-Z0-9]+)\s*-", f.name)
            if not by_code:
                folders[f.parent].append(f)
            elif code:
                folders[root / code[1]].append(f)
    for d, fs in folders.items():
        if is_voice_folder(d) and not by_code and len(folders) > 1:
            continue
        rest = {f: seconds(f) for f in fs}
        n_song = 0
        while True:
            long = [v for v in rest.values() if v >= MIN_S]
            if len(long) < 3:
                break
            ref = collections.Counter(round(v / 2) for v in long).most_common(1)[0][0] * 2  # rounded to 2 s
            same = [f for f, v in rest.items() if abs(v - ref) <= 3]
            rest = {f: v for f, v in rest.items() if f not in same}
            short = short_names(same)
            whole = [f for f in same if f.stem == d.name]  # "3. Yogi/3. Yogi.wav" is the song itself
            stems = [f for f in same if is_stem(short[f]) and f not in whole]
            groups = {group_of(short[f]) for f in stems}
            # a second length in the same folder is another song only when it is a complete one, else left-overs
            if len(stems) < (3 if n_song == 0 else 5) or (n_song and not groups & {"drums", "bass"}) or groups <= {"vocals"}:
                continue
            for sub, more in folders.items():
                if sub != d and is_voice_folder(sub) and not by_code and (d in sub.parents or sub.parent == d.parent):
                    stems += [f for f in more if is_stem(f.name) and abs(seconds(f) - ref) <= 3]
            mixes = whole or [f for f in same if MIX.search(short[f]) and not NOT_MIX.search(short[f]) and f not in stems and len(Path(short[f]).stem) < 28]
            n_song += 1
            out.append((d.name + (f" ({ref} s)" if n_song > 1 else ""), stems, min(mixes, key=lambda f: len(f.name)) if mixes else None))
    return out


def archive() -> list[dict]:
    """Songs picked from archive.org (archive_items.json); unpacked archives are searched for songs here."""
    out, ids = [], set()
    for item, spec in json.loads(ITEMS.read_text()).items() if ITEMS.exists() else ():
        root = RAW / "archive" / item
        songs = [(s["title"], [root / f for f in s["stems"]], root / s["mix"] if s.get("mix") else None) for s in spec["songs"]]
        songs = [s for s in songs if all(f.exists() for f in (*s[1], *([s[2]] if s[2] else [])))]
        for f in spec["files"]:
            if f.get("unpack") and (root / f["name"]).exists():
                stem = os.path.splitext(os.path.basename(f["name"]))[0]
                found = unpacked_songs(root / (f["name"] + ".d"), by_code=spec["artist"] == "Robert del Naja")
                songs += [(stem if len(found) == 1 else f"{stem} / {t}", a, m) for t, a, m in found]
        for title, stems, mix in songs:
            sid = "ia-" + slug(f"{spec['artist']} {title}")[:64].strip("-")
            while sid in ids:
                sid += "-b"
            ids.add(sid)
            entries = stems_from(stems)
            if len(entries) >= 3:
                out.append({"id": sid, "source": "archive", "artist": spec["artist"], "title": title, "genre": spec["genre"], "licence": spec["licence"],
                            "url": f"https://archive.org/details/{item}", "stems": entries, "mix": rel(mix) if mix else None})
    return out


def main() -> int:
    """CLI entry point."""
    songs = musdb() + albumdb() + mshoxx() + jazzsamba() + archive()
    ids = collections.Counter(s["id"] for s in songs)
    assert max(ids.values(), default=0) <= 1, [i for i, n in ids.items() if n > 1]
    write_json(CATALOG, songs)
    for src, n in collections.Counter(s["source"] for s in songs).items():
        mine = [s for s in songs if s["source"] == src]
        print(f"[catalog] {src}: {n} songs, {len({s['artist'] for s in mine})} artists, median {sorted(len(s['stems']) for s in mine)[n // 2]} stems")
    return 0


if __name__ == "__main__":
    sys.exit(main())

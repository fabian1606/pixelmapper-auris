"""MusiLux: manifest of all shows, the table for the report and two charts.

Reads musilux/shows/*.json, musilux/stats.json and raw/metadata/songs.csv; writes
musilux/manifest.json, musilux/report.md, musilux/gap_beats.png, musilux/hold_seconds.png.

Usage (repo root): $PY src/training/gen/extref/musilux_report.py   (after musilux_build + musilux_stats)
"""
import csv
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

from gen.extref.common import DATA_ROOT, write_json_atomic  # noqa: E402
from gen.extref.musilux_songs import identify  # noqa: E402
from gen.extref.musilux_stats import BEAT_BINS  # noqa: E402

ROOT = os.path.join(DATA_ROOT, "musilux")
DATE_CHECKED = "2026-12-20"


def program_length(p: dict) -> float:
    """Length of a program in seconds: the declared length when plausible, else the last event."""
    last = p["last_event_s"]
    if p["length_s"] and last <= p["length_s"] <= 1.3 * last + 30:
        return p["length_s"]
    return last


def pick_primary(programs: list[dict], stats: dict, csv_duration: float | None) -> dict | None:
    """The program that belongs to the song: closest to the song length, else the one with most changes."""
    distinct = [p for p in programs if not p["duplicate_of"]]
    if not distinct:
        return None
    if csv_duration:
        return min(distinct, key=lambda p: abs(program_length(p) - csv_duration))
    return max(distinct, key=lambda p: stats.get(p["id"], {}).get("n_changes", 0))


def designer_bpm(programs: list[dict]) -> float | None:
    """Tempo the designer wrote into a cue name ("STB 128/64/32/16" = strobe rates at 128 BPM)."""
    for p in programs:
        for e in p["events"]:
            m = re.match(r"\s*STB\s+(\d+(?:\.\d+)?)", e.get("cue_name") or "")
            if m:
                return float(m.group(1))
    return None


def build_manifest() -> list[dict]:
    with open(os.path.join(ROOT, "raw", "metadata", "songs.csv"), encoding="utf-8") as f:
        csv_rows = {r["name"]: r for r in csv.DictReader(f)}
    with open(os.path.join(ROOT, "stats.json"), encoding="utf-8") as f:
        stats = json.load(f)
    rows = []
    for name in sorted(os.listdir(os.path.join(ROOT, "shows")), key=str.lower):
        with open(os.path.join(ROOT, "shows", name), encoding="utf-8") as f:
            show = json.load(f)
        sid = show["show"]
        # Song length as given by the dataset authors (own row or the "<show>_<genre>" validation row).
        dur = None
        for cname, r in csv_rows.items():
            if (cname == sid or cname.rsplit("_", 1)[0] == sid) and r.get("duration_s"):
                dur = float(r["duration_s"])
                break
        primary = pick_primary(show["programs"], stats, dur)
        st = stats.get(primary["id"], {}) if primary else {}
        ident = identify(sid, csv_rows)
        rows.append({
            "show": sid, **ident, "genre": None, "split": (csv_rows.get(sid) or {}).get("split") or None,
            "duration_csv_s": dur, "primary_program": primary["id"] if primary else None,
            "program_length_s": round(program_length(primary), 1) if primary else None,
            "first_event_s": primary["first_event_s"] if primary else None,
            "frame_format": primary["frame_format"] if primary else None,
            "n_programs": sum(1 for p in show["programs"] if not p["duplicate_of"]),
            "n_duplicate_programs": sum(1 for p in show["programs"] if p["duplicate_of"]),
            "has_cue_xml": show["has_cue_xml"], "n_fixtures": show["n_fixtures"],
            "bpm_designer": designer_bpm(show["programs"]), "stats": st,
            "licence": "CC BY-NC 4.0", "licence_url": "https://creativecommons.org/licenses/by-nc/4.0/",
            "source_url": "https://huggingface.co/datasets/JoeyyyD/MusiLux", "date_checked": DATE_CHECKED,
        })
    write_json_atomic(os.path.join(ROOT, "manifest.json"), {
        "source": "MusiLux (Deng et al., AuraLuxMuse, SIGGRAPH Asia 2026)",
        "source_url": "https://huggingface.co/datasets/JoeyyyD/MusiLux", "licence": "CC BY-NC 4.0",
        "date_checked": DATE_CHECKED, "time_unit": "seconds = console ticks / 30", "shows": rows})
    return rows


def charts(rows: list[dict], stats: dict) -> None:
    """Pooled spacing in beats (shows with a tempo grid) and how long a look stays (all shows)."""
    hist = {str(b): 0 for b in BEAT_BINS}
    for r in rows:
        for k, v in (r["stats"].get("gap_beats_hist") or {}).items():
            hist[k] += v
    fig, ax = plt.subplots(figsize=(5, 3.2), dpi=110)
    ax.bar(list(hist), [v / max(1, sum(hist.values())) * 100 for v in hist.values()], color="#4a6fa5")
    ax.set_xlabel("Abstand zum vorigen Wechsel (Schläge)")
    ax.set_ylabel("Anteil der Wechsel (%)")
    ax.set_title("MusiLux: Abstand zwischen Licht-Wechseln", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "gap_beats.png"), facecolor="white")
    plt.close(fig)
    holds = []
    for r in rows:
        with open(os.path.join(ROOT, "shows", r["show"] + ".json"), encoding="utf-8") as f:
            show = json.load(f)
        for p in show["programs"]:
            if p["id"] == r["primary_program"]:
                t = sorted({e["t"] for e in p["events"] if e["kind"] == "cue"})
                holds += list(np.diff(t))
    holds = np.array(holds)
    fig, ax = plt.subplots(figsize=(5, 3.2), dpi=110)
    edges = [0, 0.5, 1, 2, 4, 8, 16, 32, 64, 1e9]
    labels = ["<0,5", "0,5–1", "1–2", "2–4", "4–8", "8–16", "16–32", "32–64", ">64"]
    counts = np.histogram(holds, edges)[0]
    ax.bar(labels, counts / max(1, counts.sum()) * 100, color="#4a6fa5")
    ax.set_xlabel("Dauer eines Licht-Zustands (Sekunden)")
    ax.set_ylabel("Anteil (%)")
    ax.set_title("MusiLux: wie lange bleibt ein Zustand stehen", fontsize=10)
    plt.setp(ax.get_xticklabels(), rotation=30, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "hold_seconds.png"), facecolor="white")
    plt.close(fig)


def _fmt(v, digits=1) -> str:
    return "–" if v is None else (f"{v:.{digits}f}" if isinstance(v, float) else str(v))


def write_report(rows: list[dict]) -> None:
    """Markdown table of all shows plus pooled numbers."""
    lines = ["# MusiLux — all shows", "",
             "Times are console ticks / 30 (seconds from the start of the timecode). `cues` = lasting changes "
             "(Goto / Go), `bumps` = temporary accents (Temp / Flash). `grid` = tempo found from the cue times "
             "alone (double / half / dotted tempo cannot be told apart); `STB` = tempo the designer wrote into a cue name.",
             "",
             "| show | song | how sure | length s (csv / program) | first cue s | cues | bumps | changes / min | "
             "grid BPM | STB BPM | on beat (chance) | programs |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        st = r["stats"]
        tempo = st.get("tempo") or {}
        song = "–"
        if r["title"]:
            song = r["title"] + (f" — {r['artist']}" if r["artist"] else "")
        grid = f"{tempo['bpm']:.1f}" if st.get("grid_found") else "no grid"
        on_beat = (f"{tempo['share_on_beat'] * 100:.0f} % ({tempo['chance_on_beat'] * 100:.0f} %)"
                   if st.get("grid_found") else "–")
        lines.append(f"| {r['show']} | {song} | {r['confidence']} | {_fmt(r['duration_csv_s'])} / "
                     f"{_fmt(r['program_length_s'])} | {_fmt(r['first_event_s'])} | {st.get('n_cue_events', 0)} | "
                     f"{st.get('n_bumps', 0)} | {_fmt(st.get('changes_per_min'))} | {grid} | "
                     f"{_fmt(r['bpm_designer'], 0)} | {on_beat} | {r['n_programs']} |")
    with open(os.path.join(ROOT, "report.md.tmp"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(os.path.join(ROOT, "report.md.tmp"), os.path.join(ROOT, "report.md"))


def main() -> None:
    rows = build_manifest()
    with open(os.path.join(ROOT, "stats.json"), encoding="utf-8") as f:
        stats = json.load(f)
    charts(rows, stats)
    write_report(rows)
    named = [r for r in rows if r["confidence"] == "named"]
    likely = [r for r in rows if r["confidence"] == "likely"]
    print(f"shows {len(rows)}; named {len(named)}; likely {len(likely)}; "
          f"grid found {sum(1 for r in rows if r['stats'].get('grid_found'))}")


if __name__ == "__main__":
    main()

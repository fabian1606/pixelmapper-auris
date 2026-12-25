# External real-world yardsticks (workstream X)

Two human-made references on real music, prepared so the pattern model can be measured
without annotation work. **Internal measurement only: nothing here is redistributed and
nothing is trained on.** Data: `data/gen/extref/` (gitignored).

| source | what | audio | licence (live pages, 2026-12-20) |
|---|---|---|---|
| `ssme` — Socially Significant Music Events (TU Delft), https://osf.io/eydxk/ | 402 EDM tracks, expert marks: 435 drops, 596 builds, 372 breaks (whole seconds) + listener-comment times | yes, mp3 | OSF project states **no licence**. Readme / SIGMM article: tracks are "distributed under the Creative Commons license" (uploader's choice on SoundCloud in 2014, variant per track not recorded); annotations: no statement |
| `musilux` — MusiLux, https://huggingface.co/datasets/JoeyyyD/MusiLux | 45 grandMA2 timecode exports (98 distinct programs) by lighting designers | no | CC BY-NC 4.0 (lighting data), code MIT |

## Loader

```python
import sys; sys.path.insert(0, "src/training")
from gen.extref.load import load_ssme, load_musilux, load_all, count_events
```

* `load_ssme(root=None, include_comments=False, include_invalid=False) -> list[RefTrack]`
* `load_musilux(root=None, primary_only=True, identified_only=False) -> list[RefTrack]`
* `load_all() -> {"ssme": [...], "musilux": [...]}`, `count_events(tracks) -> {type: n}`
* `RefTrack`: `source, id, audio_path | None, duration_s, time_zero, title, artist, genre, licence, source_url, events, meta`, `events_of(*types)`
* `RefEvent`: `type, time, end | None, strength | None, annotator, agreement | None, extra`, `is_span`

Event types — SSME: `drop` (point), `build`, `break` (spans), optional `*_comment` (points).
MusiLux: `cue` (lasting change; `strength`, `extra["hold_s"]`, `dim_jump`, `fade_s`, `cue_name`),
`bump` (temporary accent, `end` = release), `off`. Neither source says how many annotators
agree: `agreement` is always None.

For a MusiLux song you own, put the file at `data/gen/extref/musilux/audio/<show>.mp3`
(or .wav / .flac / .m4a / .ogg); `audio_path` then points to it.

## What the files are (worked out here)

**SSME.** Split zip (`.z01`–`.z15` + `.zip`; the readme's "z[01-18]" is a typo, the archive's own
index says 16 parts and all 804 members pass their CRC). Files are named by SoundCloud track id.
Per track a `.mat` with `drop`, `build_start/_end`, `break_start/_end` (experts, whole seconds) and
`*_tc` (listener comments). A time of 0 is a placeholder for "none" (removing them gives exactly
the published totals). 63 tracks have no expert mark. Two spans end before they start (flagged
`invalid`). Annotators are not named, no per-annotator data.

**MusiLux.** `original_timecode/<show>.xml` may hold several timecode objects; each has tracks
(one per executor) with events `time`, `command`, `pressed`, cue reference.
* **Time unit: console ticks of 1/30 s**, independent of `frame_format` (10 shows say 25 FPS).
  Evidence: 9 shows carry the tempo in a cue name ("STB 128/64/32/16"); the tempo found from the
  cue times at 30 ticks/s equals it (or its double / dotted value) in all 9. Program lengths of
  25-FPS shows match the authors' song lengths only at /30. The authors' code also uses 30.
* **Time 0 = start of the timecode.** Not provable as song start without audio. For 15 of 31 shows
  with a known song length the program length is within 3 s of it; in `viva` and `guanghuisuiyue`
  cues named after song positions ("1.43") sit at that time (±1 s). `viva`, `tryeverything`,
  `show2` cover only part of the song. Estimate one constant offset per song once audio exists.
* `original_cue/<show>.xml`: sequences with the values STORED per cue (tracking). Strength of a cue
  event = share of the show's fixtures whose tracked values differ from the look before
  (`strength`), plus mean dimmer change (`dim_jump`). `jueai`, `wangfei` have no sequence export:
  strength there = share of fixtures stored in the cue (`strength_basis: "stored"`); `kill_it` has none.
* Timecode → sequence numbering differs by export (as-is or minus one); resolved per sequence by
  matching cue numbers.

## Commands (repo root)

```bash
PY=data/.tools/venv/bin/python; X=src/training/gen/extref
$PY $X/fetch_ssme.py        # 1.9 GB, md5-verified, resumable
$PY $X/ssme_build.py        # unpack (CRC), manifest.json, annotations/<id>.json
$PY $X/ssme_sync.py         # bass-step check of every drop / break start -> sync_check.json (2 min)
$PY $X/fetch_musilux.py     # 6.1 GB, sha256-verified, resumable (--small: timecodes only)
$PY $X/musilux_build.py     # shows/<show>.json (about 8 min; --force / show names to redo)
$PY $X/musilux_stats.py     # stats.json: tempo from the cue grid, spacing, holds
$PY $X/musilux_report.py    # manifest.json, report.md, charts
$PY $X/raveform_overlap.py  # Raveform track list vs FMA audio we hold (reads the list only)
$PY $X/sanity.py            # tracks and events per source and type
$PY -m pytest $X -q
```

## Files

| file | purpose |
|---|---|
| `common.py` | paths, resumable checksum-verifying downloader |
| `split_zip.py` | reader for split zip archives (index, CRC) |
| `remote_zip.py` | read single members of a remote zip by Range requests |
| `fetch_*.py`, `ssme_build.py`, `ssme_sync.py` | SSME pipeline |
| `musilux_parse.py`, `musilux_build.py`, `musilux_stats.py`, `musilux_songs.py`, `musilux_report.py` | MusiLux pipeline |
| `load.py`, `sanity.py`, `test_load.py` | loader, counts, tests |

## Not done on purpose

* No per-track licence lookup at SoundCloud: its robots.txt forbids automated access for agents,
  the oEmbed endpoint carries no licence anyway, and the API needs a registered app. With an own
  SoundCloud API key the `license` field can be read per id (ids are in `ssme/manifest.json`).
* No audio for MusiLux songs was fetched.

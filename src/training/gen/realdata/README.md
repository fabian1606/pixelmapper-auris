# realdata — real reference audio for the realism benchmark (workstream D)

Full-length, CC-licensed real tracks per genre bucket from the Free Music Archive
dataset (FMA, https://github.com/mdeff/fma). Used only for pattern statistics
(generated vs real) — non-commercial research, no redistribution of the audio.

## Files

| file | purpose |
|---|---|
| `fma_rules.py` | genre buckets (FMA genre ids), tiers, hard exclusions, licence whitelist |
| `select_fma.py` | deterministic selection -> `data/gen/real/fma/selection.csv` |
| `zip_remote.py` | zip64 central directory + member extraction over HTTP Range (stdlib only) |
| `fetch_fma.py` | resumable download + CRC32 + decode check -> `audio/<track_id>.mp3`, `manifest.csv` |
| `plausibility.py` | librosa tempo on a 60 s middle excerpt, flags per bucket -> `plausibility.csv` |
| `test_realdata.py` | offline tests (zip parsing for stored/deflate/bzip2 zip64, licences, tiers, split) |

## Exact commands (repo root)

```bash
PY=data/.tools/venv/bin/python
$PY src/training/gen/realdata/fetch_fma.py --build-index        # ~9 MB central directory -> cache/fma_full_index.csv
$PY src/training/gen/realdata/select_fma.py --target 100 --seed 20261219
nohup $PY src/training/gen/realdata/fetch_fma.py --workers 3 \
  > data/gen/logs/D-fetch_fma.log 2>&1 &               # resumable: re-run the same command
$PY src/training/gen/realdata/fetch_fma.py --reverify          # optional: re-run decode checks on local files (no network)
$PY src/training/gen/realdata/plausibility.py --workers 4      # after the download
$PY -m pytest src/training/gen/realdata -q
```

## Source and licences (checked live 2026-12-19)

- FMA README (https://github.com/mdeff/fma): code MIT; metadata CC BY 4.0;
  "We do not hold the copyright on the audio and distribute it under the license chosen by the artist.";
  "The dataset is meant for research purposes." No separate terms-of-use section.
- Download: `https://os.unil.cloud.switch.ch/fma/fma_full.zip` (README: 106,574 untrimmed tracks, 879 GiB,
  sha1 0f0ace23fbe9ba30ecb7e95f763e435ea802b8ab). HEAD: 200, `Accept-Ranges: bytes`, 943,642,698,636 B.
  The zip is zip64, 106,576 members, every member bzip2-compressed (method 12). We never fetch the whole
  archive: only the tail (EOCD), the central directory (8.6 MB) and the selected members.
- Per-track licence: `raw_tracks.csv` `license_url` / `license_title` (artist-chosen). Allowed:
  - CC BY / BY-SA / BY-NC / BY-NC-SA, any version or port (deeds checked: share + adapt allowed;
    NC = "not primarily intended for commercial advantage or monetary compensation"; SA only binds when
    adaptations are distributed). Our use: internal statistics, nothing redistributed.
  - CC0 1.0 and Public Domain Mark 1.0 ("copy, modify, distribute and perform the work, even for
    commercial purposes, all without asking permission"), legacy CC public-domain dedication.
  - Excluded: anything with ND (by-nd 4.0 deed: "If you remix, transform, or build upon the material,
    you may not distribute the modified material." — excluded as instructed), FMA_License,
    "Sound Recording Common Law", sampling+, Free Music Philosophy, Art Libre and any non-CC URL.
- The manifest records licence title + URL + FMA track URL (attribution) per track.

## Selection criteria (`select_fma.py`, seed 20261219)

1. licence whitelist above; duration 90–420 s; bit rate >= 128 kbit/s; member present in the zip.
2. Buckets by FMA genre ids (track `genres` list, see `fma_rules.py`):
   house {House}, techno {Techno}, dnb {Drum & Bass, Jungle}, hiphop {Hip-Hop, Rap, Alternative Hip-Hop,
   Hip-Hop Beats}, pop {Pop, Synth Pop}, band {Rock, Indie-Rock, Power-Pop, Garage}.
3. Tracks carrying genres of two buckets (e.g. House + Techno, Rock + Pop) are skipped as ambiguous;
   tracks with a hard-excluded genre (Experimental family, Ambient, Noise, IDM, Glitch, Breakcore,
   Chiptune, Metal, Lo-Fi, Experimental Pop, Folk/Jazz/Classical/Blues/Country families, Spoken,
   Soundtrack, Easy Listening) are skipped.
4. Tier 0 = only bucket genres + neutral parents (Electronic/Dance); tier 1 = plus "near" genres
   (e.g. house + Disco/Funk, dnb + Breakbeat/Dubstep, band + Punk/Post-Punk/Psych-Rock);
   tier 2 = anything else not excluded. Filled tier by tier in seeded-hash order (no popularity bias).
5. At most 2 tracks per artist per bucket; target 100 per bucket; byte-identical audio (same CRC32 + size)
   only once.
6. Post-download loop: `manifest.csv` holds the *decoded* length; tracks whose true length is outside
   90–420 s (FMA metadata duration is sometimes wrong) are excluded on the next `select_fma.py` run and
   replaced by the next candidate; `fetch_fma.py` then downloads the replacements and prunes the old files.
7. `split`: per bucket, artists shuffled by seeded hash and greedily put into the smaller half
   -> artist-disjoint "a"/"b" halves of (almost) equal track count, for a real-vs-real sanity check.

## Result (2026-12-19)

503 tracks, all CRC32-verified and fully decoded, 3.9 GB on disk:
house 65, techno 98, dnb 40, hiphop 100, pop 100, band 100.
Licences: BY-NC-SA 337, BY-NC 77, BY 65, BY-SA 24 (no CC0/PD track survived the genre filters).

## Gotcha: mp3 length via soundfile

libsndfile 1.2.2's header frame count (`sf.info(...).frames`, also used by `sf.blocks`) overestimates
some FMA VBR mp3s by up to 33 % and `sf.blocks` then pads with zeros. Read with `SoundFile.read(n)` until
it returns nothing (or `sf.read`, which trims) to get the true length. 3 files (27551, 71413, 135337)
print a few `mpg123 dequantization failed` warnings but decode completely.

## Plausibility (plausibility.py, 60 s middle excerpt)

`librosa.beat.beat_track` segfaults in this venv (numba gufunc), so the check uses
`librosa.feature.tempo` twice (default 120-BPM prior and a flat 60–200 prior) and keeps the better flag.
ok / octave (half/double) / outlier per bucket:

| bucket | ok | octave | outlier | expected BPM |
|---|---|---|---|---|
| house | 58 | 3 | 4 | 110–135 |
| techno | 69 | 9 | 20 | 115–150 |
| dnb | 11 | 6 | 23 | 158–185 |
| hiphop | 52 | 39 | 9 | 65–115 |
| pop | 100 | 0 | 0 | 70–180 (range too wide to be informative) |
| band | 100 | 0 | 0 | 70–200 (range too wide to be informative) |

Reading: house is clean; techno has a slow tail (~90–117 BPM, mostly Industrial/Downtempo co-tags and
"electronic" used loosely); **dnb is noisy** — about half of the 40 tracks sit at 99–143 BPM in both
estimates (Trip-Hop/Breakbeat/Dubstep co-tags), i.e. FMA "Drum & Bass" labels are unreliable; listen or
filter `plausibility.csv` (flag == ok/octave) before using dnb for statistics. Single-estimator tempo is
itself error-prone (3:2 / 4:3 mislocks), so flags are hints, not ground truth.

## Known limitations

- **Genre-label noise**: FMA genres are artist-chosen; "Pop" contains singer-songwriter material,
  "Techno" is sometimes used for any electronic music, "Rock" spans many line-ups. The tiers and
  exclusions reduce but do not remove this; see `plausibility.csv` for tempo outliers.
- **House and dnb are short of the target** (65 and 40 tracks; techno 98) — the CC non-ND pool with clean genre
  labels is small (most electronic FMA uploads are BY-NC-ND) and the 2-per-artist cap binds
  (dnb: 23 eligible artists). Relaxing duration to 600 s or dropping the bit-rate filter adds < 5 tracks.
  Options: accept, raise the artist cap for these buckets, or add a second clean source
  (e.g. MTG-Jamendo, whose per-track CC licences would need the same live check).
- Many FMA uploads are amateur productions; mix quality varies more than in commercial music.

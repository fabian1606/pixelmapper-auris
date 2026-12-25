# compose — genre templates → Score

`compose(genre, seed, form=None, tension=None, scenario=None, variant=None) -> Score` (genres `house techno dnb hiphop pop band`), deterministic
from the seed, < 0.6 s per track (median 0.1-0.2 s). Pop, hip-hop and band tracks take their form (section order and
lengths), tempo and length from a real song of the Harmonix training split by default
(`form="rules"` or `PMGEN_FORM=rules` = the hand-written form rules, see "Real song forms"). Labels: `../LABELS.md`. Contract with the renderer: `../score.py`.

```bash
PY=data/.tools/venv/bin/python
$PY src/training/gen/compose/inspect.py --genre band --seed 1 [--bars 2] [--events]   # text dump
$PY -m pytest src/training/gen/compose src/training/gen/test_labels.py -q           # tests
PMGEN_TEST_SEEDS=50 PMGEN_LABEL_SEEDS=0,1,2,3 ...                                              # test sizes
$PY -I src/training/gen/compose/gmd_extract.py                                            # rebuild GMD data (~10 s)
$PY -I src/training/gen/compose/form_extract.py [--show 3]                                # rebuild the song-form skeletons (~1 s)
$PY src/training/gen/compose/form_report.py --seeds 500 --out data/gen/forms/report.md   # rules vs skeletons
$PY src/training/gen/compose/inspect.py --genre pop --seed 1 --form rules                 # old rule-based form of a seed
PMGEN_FORM=rules $PY src/training/gen/generate.py --out <dir> ...                         # a whole set with the old forms (A/B)
```

## Pipeline (`composer.py`)

`templates.sample_params` (tempo, meter, key, length, swing, feel, progressions, harmonic rhythm) →
`composer.plan`: `skeleton.draw` + `skeleton.to_sections` (pop / hip-hop / band: a real song's form,
tempo and length) or `form.plan_form` (rules: sections fitted to the target length) → `form.finish`
(energies, phrases) → `timeline` (beat grid; band: human tempo
curve) → `harmony.build_chords` (progressions + chord placement) → `roster.sample_roster` +
`arrange.arrange` + `stagger` (which layer plays in which bar) → `drums` → `bass` → `keys` (chords, pads, piano, organ, arps, strums) → `melody` (vocal, lead,
pluck, chops, rap, riffs, doubles, call & response) → `fx` (risers, sweeps, impacts, filters, fades) → `variation` (filter rides,
velocity movement) → `tension` (pop / hip-hop / band: lifts, builds, stops … with their labels) → scenario controls (only with a spec, see "Scenario controls") → `humanize` (grid time, swing, micro-timing, velocity) → `Score` with `meta["facets"]` bookkeeping.

Every generator writes *planned* events per bar (`part.Ev`) with the **base pattern key** in force;
timing / velocity are added only at the end. So the grid content of a bar is a pure function of its
base keys + deviation → the facet labels are exact (asserted by `test_labels.py`).

## Templates and their sources

Sources (numbers computed by a research helper on 2026-12-19 from public annotation sets unless noted):
GiantSteps Tempo (664 Beatport previews), Harmonix Set (912 pop tracks: tempo, length, meter, section
lengths), McGill Billboard (890 Hot-100 songs: meter, harmonic rhythm, progressions), de Clercq &
Temperley 2011 rock corpus (chord roots), Beatport/EDMProd analyses and producer guides (EDM mode,
arrangement), Roger Linn interview (MPC swing 50–75 %). "est." = estimate without a corpus.

| genre | tempo (BPM, mixture of truncated normals) | evidence |
|---|---|---|
| house | 75 % N(124, 2) + 25 % N(124, 3.5), 118–130 | GiantSteps deep/tech house medians 123 / 127 |
| techno | 55 % N(128, 4) + 45 % N(134, 5), 120–145 | GiantSteps p10–p90 117–136 (2015) + modern trend higher (est.) |
| dnb | 75 % N(174, 1.3) + 25 % N(170, 4.5), 160–178 | GiantSteps: 58 % at 174, 18 % at 170 |
| hiphop boom bap (55 %) | 80 % N(90, 5) + 20 % N(84, 8), 70–100 | Harmonix hip-hop lower cluster 84–98 |
| hiphop trap (45 %) | N(145, 8), 128–165, half-time snare on 3 | practitioner guides 130–160 |
| pop | 40 % N(92, 8) + 60 % N(122, 8), 68–140 | Harmonix pop median 119, p10 78, p90 135 (bimodal) |
| band | 45 % N(102, 14) + 55 % N(132, 18), 70–175 | Harmonix rock/alt sd ~25–30 (est. shape) |

Measured over 60 seeds: house p10/50/90 = 122/124/127, techno 126/131/137, dnb 170/174/176,
hiphop 86/94/149, pop 91/107/127, band 98/114/143.

* **Length** (min, truncated normal): house 3.9±0.6, techno 4.2±0.5, dnb 4.0±0.6 (club radio-edit
  lengths inside the 5-min cap), hiphop 3.4±0.6, pop 3.4±0.55, band 3.6±0.7 (Harmonix: pop 3.56±0.72,
  hip-hop 3.53±0.74, rock 4.46±1.5; chart pop trend ~3:10–3:40).
* **Meter**: pop 4/4 95.5 %, 3/4 2 %, 6/8 2.5 %; band 93 / 3 / 4 % (McGill: 4/4 93 %, 12/8 3.6 %,
  3/4 1.9 %, 6/8 1.2 %; Harmonix rock/alt 8–12 % compound). 6/8 = 2 counted dotted-quarter beats at
  38–72 BPM; club and hip-hop always 4/4.
* **Mode**: house minor 60 / dorian 8 / major 32 %; techno minor 60 / phrygian 20 / dorian 10 / major 10;
  dnb minor 80 / dorian 5 / major 15; hiphop minor 72 / dorian 8 / major 20; pop major 48 / minor 47 /
  mixolydian 5 (Top-10 minor share ~45–60 % since 2010s); band major 62 / minor 28 / mixolydian 10
  (rock: 75.8 % major chords). Tonic uniform; band weights E A D G C ×2 (Billboard chord counts).
* **Progressions** (`templates.PROGS`, roman numerals): house 2-chord vamps (i7–iv7, i7–bVII, Imaj7–IVmaj7,
  ii7–V7), 4-chord minor loops; techno one chord (i, i7) ~55 %, i–bII (phrygian), i–bVII; dnb i7–bVImaj7,
  i9–iv9, i–bVI–bIII–bVII; hiphop soul loops (i7–iv7, ii7–V7–Imaj7, Imaj7–vi7–ii7–V7); pop I–V–vi–IV,
  vi–IV–I–V, I–vi–IV–V, IV–I–V–vi, borrowed iv / bVII, minor i–bVI–bIII–bVII; band I–IV–V–IV, I–bVII–IV–I,
  V–IV–I, I–bVI–bVII–I, I7–IV7–I7–V7 (de Clercq & Temperley: IV-V-I, V-IV-I, bVII-IV-I most common).
  Harmonic groups: A verse/main, B chorus/hook, C bridge, P pre-chorus (club tracks mostly share one).
* **Harmonic rhythm** (bars per chord): house {1: .45, 2: .45, 4: .1}, techno {2, 4, 8}, dnb {1: .3, 2: .5,
  4: .2}, hiphop {1: .45, 2: .45, ½: .1}, pop {1: .65, ½: .15, 2: .2}, band {1: .55, ½: .25, 2: .2}
  (McGill: 0 changes in 27 % of bars, 1 in 51 %, 2 in 19 %; median 0.99 changes/bar). Measured chord
  spans per bar: house .63, techno .13, dnb .49, hiphop .74, pop .97, band 1.08.
* **Forms, rule-based** (`form.py`; club genres always, pop / hip-hop / band only with `form="rules"`;
  Harmonix medians: intro 4–8, verse 8/16, pre-chorus 8/4, chorus 8 (16), bridge 8;
  EDM guides: multiples of 8/16, DJ intros/outros 16–32, builds 4–16):
  club = intro(16|32, DJ staged) groove(16|32) [break(8–32) buildup(4–16) drop(16|32)]×1–2 [groove] outro(16|32, DJ);
  dnb = intro(16|32, filtered or DJ) buildup drop(32|64) break(16|32, 30 % half-time) buildup drop(32) outro;
  hiphop = intro(4|8) [verse(16, sometimes 8/12/24) hook(8|16)]×2–3 [bridge 8] outro(4|8);
  pop = intro verse [pre-chorus (55 % = build-up with roll)] chorus (drop after a build) [post-chorus drop in
  20 % "EDM-pop"] ×2, bridge/breakdown, [pre-chorus], chorus ×1–2, outro (50 % final hit / 30 % fade);
  band = intro verse [pre] chorus ×2–3, solo (55 %), bridge (40 %), breakdown (25 %), choruses, outro
  (60 % final hit, ritardando 40 %). Sections are shrunk / doubled / repeated to fit the target length.
  Phrases: 8 bars in club music, 4 (sometimes 8 in long choruses) elsewhere; a section that is no
  multiple of 4 ends with a shorter phrase (9 = 4 + 4 + 1).
* **Swing** (16th-note ratio): house 45 % straight else N(.56,.025) .51–.62; techno / dnb 70 % straight
  else .50–.55; boom bap N(.58,.035) .50–.66 (50 % of tracks swing 8ths instead of 16ths); trap straight;
  pop 80 % straight. Applied to all programmed grid parts (groove quantise), never to pads / fx.
* **Band tempo drift** (`timeline.human_tempo`): AR(1) wander ±0.4–3.5 % (sd 1.5 %), chorus push
  0–2.5 %, 6 % chance of a tempo step ±3–8 % at a section start, 40 % ritardando over the last 1–4 bars
  (−8…−30 %).

## Real song forms (`form_extract.py`, `skeleton.py`)

Why: the rules draw section order, lengths, tempo and track length independently, so what real songs
correlate (form with tempo and length, odd section lengths, songs without intro, post-choruses,
interludes) is lost. For **pop, hip-hop and band** the composer therefore draws the *skeleton* of one
real song — ordered sections with their lengths in bars, meter, tempo — and fills it with its own
music. House, techno and dnb keep the rules (see "Club genres" below).

**Data**: Harmonix Set annotations (MIT, `data/gen/forms/SOURCE.md`), already local in
`data/train/harmonix/annotations/`. **Only the 730 songs of the `train` list of
`data/train/cache/splits.json`** (the split the transfer probe evaluates with) are read;
val and test ids are written to `forms/heldout.json`, the loader refuses a library that contains one,
and `test_skeleton.py` fails if one appears.

**Extraction** (`form_extract.py`, ~1 s, rerunnable → `forms/skeletons.json`, `stats.json`):
* Section lengths are counted in **annotated downbeats** between boundaries snapped to the nearest
  downbeat (83 % of the 7209 boundaries are within 0.1 beat of one, the rest are pickups); nothing is
  derived from seconds or a tempo guess. Tempo = median annotated beat interval (6/8: the annotated
  8th-note rate / 3 = dotted quarters).
* Irregular lengths are **kept**: 7-, 9-, 10-, 17-bar sections are real (in generated tracks 25 % of
  the pop, 17 % of the hip-hop and 32 % of the band sections are no multiple of 4 bars). The composer handles any length ≥ 2.
* Bars with an odd beat count (a 2/4 bar in 4/4) count as one bar; 66 usable pop / hip-hop / band songs
  have at least one. Songs with > 10 % such bars (23, mostly metal / prog / rock) or a main bar of not
  3, 4 or 6 beats (2) are dropped: the composer has one meter per track.
* `silence` (always the leading section) and `end` are no sections. `transition` sections ≤ 4 bars
  (19) and 1-bar sections (13) join the previous section; longer transitions (33) are interludes.
  Sections that snap to 0 bars vanish (3).
* Labels: digits are stripped (`verse2`, `chorus3`), 101 raw labels map to 12 functions (table
  `LABELS`); unknown labels become `other`, songs with > 25 % of their bars in `other` are dropped (4).
* Result: **701 skeletons** from 730 train songs (29 dropped). Usable (music span 1.5–5 min, ≥ 4
  sections): pop 359 (Pop 327, R&B 21, Reggaeton 11; 7 too long), hip-hop 109 (3 too long), band 104
  (Country 31, Alternative 25, Rock 17, Funk/Disco 12, Metal 11, Classic Rock 4, Grunge 3, Blues 1; 16
  too long), plus 85 Dance/Electronic ("dance" bucket, not used) and 2 without a bucket.

**Drawing** (`skeleton.draw`): the template first draws meter, drum style, key, swing … as before;
then one skeleton is drawn uniformly from the pool of its genre bucket with the same meter and a tempo
inside the style's window, and **tempo and length are the song's**: tempo × jitter (log-normal, sd
2 %, limited to ±5 %, and to the window and a 1.5–5 min music span), length = bars at that tempo.
* Tempo windows (`TEMPO_WINDOW`) = template ranges widened where real songs exist: pop 62–165 (347 of
  353 4/4 songs reachable), band 62–175 (92 of 95), boom bap 68–112 (73 songs), trap 128–165 (47
  songs). 12 hip-hop songs at 113–127 BPM fit neither hip-hop style and are not used.
* **Trap** is counted at double time (LABELS.md): songs annotated at 64–82.5 BPM also serve trap with
  tempo × 2 and every section's bars × 2 (25 of the 47 trap candidates), same length in seconds. The
  boom bap / trap share stays the template's.
* 3/4 and 6/8 are rare, so pop and band share their songs of that meter: 6/8 has 11 skeletons; 3/4 has
  2, fewer than `MIN_POOL = 5`, so 3/4 tracks (≈ 2–3 %) keep a rule-based form.
* The same seed gives different tracks in the two modes (tempo, form and everything after differ);
  the template draws before the form (meter, key, drum style, progressions) are the same.

**Mapping to section kinds** (`skeleton.to_sections`; only LABELS.md kinds are used): intro → intro;
verse → verse; prechorus → prechorus (pop: 55 % build-ups whose chorus drops); chorus → chorus
("hook" in hip-hop); postchorus → name `postchorus`, kind chorus (pop: in 50 % of the tracks kind drop
= EDM-pop instrumental drop); bridge → bridge (pop 35 % a `break`, hip-hop 40 % breakdown state); solo
→ kind bridge, flags `solo` + `inst`; inst / long transition / `intro` or `outro` in mid-song / other →
name `inst`, kind groove, flag `inst` (the last section of a song becomes the outro instead); break →
break (breakdown); build → buildup with a roll when the next section can drop; outro → outro. Label
variants add `inst` (instrumental verse / chorus: no vocals) and `quiet` (energy −0.2). Harmonic
groups stay A (intro, verse, inst, outro) / B (chorus, post-chorus) / C (bridge) / P (pre-chorus). The
final hit (`ending`) is drawn for whatever the last section is (38 % of the pop skeletons end on a
chorus).

**Arrangement with real forms**: `arrange.py` rests the vocals in `inst` sections and brings in a lead
instrument for solos; no section can be silent any more (the late-entry and live-kit rules could
switch off everything a short section had — this also changes ≈ 5 % of rule-based pop tracks, which
used to start with a silent intro). `band.py`: interludes play the intro riff over the full band,
build-ups are arranged like pre-choruses, the late drum entry is only for the opening section, quiet
sections drop the distorted guitar. Drum fills / crashes use the distance to the section start (fills
at bars 4, 8 and at the section end of a 9-bar chorus), GMD loops wrap inside a section, chord loops
restart at every section, melodies use 4-bar phrases with a shorter last one.

**Record**: `Score.meta["form"]` = `{mode, source: "harmonix" | "rules", skeleton_id, skeleton_genre,
skeleton_bpm, skeleton_bars, bar_multiplier, tempo_jitter, skeleton_form}` or `{mode, source:
"rules", fallback}` (`fallback`: `too_few_skeletons`, `library_missing`). Without the library
(`data/gen/forms/` is data, not code) `auto` warns once and uses the rules; `form=
"skeleton"` raises.

**Numbers** (500 seeds per mode, `forms/report.md`; tempo / length = p10 / p50 / p90):

| genre | mode | tempo BPM (4/4) | length min | distinct forms (names + lengths) | distinct name sequences | most common form |
|---|---|---|---|---|---|---|
| pop | rules | 87 / 116 / 129 | 2.70 / 3.41 / 4.11 | 444 | 58 | 0.8 % |
| pop | skeletons | 81 / 116 / 133 | 2.46 / 3.38 / 4.09 | 279 (266 songs) | 236 | 1.4 % |
| hiphop | rules | 85 / 130 / 153 | 2.68 / 3.22 / 4.03 | 224 | 6 | 16.8 % |
| hiphop | skeletons | 79 / 128 / 158 | 2.52 / 3.75 / 4.37 | 120 (97 songs) | 86 | 1.8 % |
| band | rules | 91 / 120 / 148 | 2.72 / 3.57 / 4.35 | 431 | 57 | 2.2 % |
| band | skeletons | 76 / 107 / 142 | 2.54 / 3.54 / 4.18 | 108 (99 songs) | 99 | 2.4 % |

* Tempo: pop is unchanged in the middle and wider at the edges (5.9 % of the 4/4 tracks are outside
  the old 68–140 range); hip-hop boom bap 74 / 89 / 104 (rules 81 / 90 / 96), trap 128 / 144 / 162
  (134 / 145 / 155), 13 % outside the old style ranges; **band is slower: median 107 instead of 120**
  (Harmonix band-like songs: Country median 94, Alternative 100, Rock 137, Metal 135; the template
  shape was an estimate). Hip-hop tracks are longer (median 3.75 instead of 3.22 min).
* Faster songs are shorter in real music: r(tempo, minutes) = −0.22 pop, −0.47 boom bap, −0.23 band
  (rules: ≈ 0 by construction).
* **Diversity, honestly**: the rules produce *more* distinct forms when lengths count (they combine
  4 / 8 / 16-bar lengths freely) but very few section orders (hip-hop: 6); skeletons give 1.7 (band), 4 (pop)
  and 14 times (hip-hop) more section orders and real lengths, but the number of forms is capped by the library: 347 pop, 120
  hip-hop (73 boom bap + 47 trap variants of 97 songs), 92 band 4/4 forms. A set with thousands of
  tracks per genre reuses every skeleton many times (with different music, key, tempo jitter).

**Club genres**: Harmonix has 85 usable Dance/Electronic train songs (118–136 BPM), but they are
vocal dance-pop: 80 of 85 have verse and chorus labels, only 14 a `break`, none a build-up or drop
label, intros have a median of 8 bars (no DJ intros). They cannot supply the breakdown / build-up /
drop states the club templates label, so house, techno and dnb keep the rules. The bucket stays in
`skeletons.json` (`"bucket": "dance"`) in case pop should later include dance-pop forms.

## Pattern libraries

* `drums_lib.py` (hand-written; breakbeats are amen-/think-like structures, not transcriptions):
  house (4otf variants, claps, 16th/offbeat/gallop hats, offbeat open hats, shakers, congas/bongos/clave,
  rides, tambourines), techno (4otf + ghost kick, 16th/offbeat/3-over-16 hats, rides, polyrhythmic
  perc/rim), dnb (two-step variants, rollers, amen-/think-like 2-bar breaks, ghosted snares, shuffled
  hats, half-time), boom bap (6 kick patterns, swung 8th/16th hats), trap (5 kick patterns, snare/clap
  on 3, 8th/16th hats + procedural 32nd / 16th-triplet rolls), pop (rock/4otf/syncopated/half-time
  kicks), band fallback (rock/drive/punk/half-time), 3/4 and 6/8 patterns. Patterns are chosen per
  role independently (combinatorial diversity), restart at section starts, can switch for choruses /
  drops ("lift") and at 16-bar boundaries.
* Fills (`drums.py`): probability by boundary level (section end > 16 > 8 > 4 bars; band .85/.6/.45/.2,
  club .6/.4/.25/.05): snare/tom/kick-snare 16th fills with crescendo (time-keepers stop), GMD performed
  fill bars (live kits), club kick drops, clap rolls and open-hat extras; crash on the next downbeat and
  at section starts; build-up rolls (quarters → 8ths → 16ths → 32nds with velocity ramp); rare extra
  ghost hits.
* Bass (`bass.py`): offbeat, syncopated templates, octave, root-8ths with approach notes, walking,
  rolling 16ths / rumble (techno), reese long notes (retriggered in drops), follow-the-kick (hip-hop, dnb
  sub, shared rhythm), 808 glides (trap; `glide` tag on the gliding note).
* Keys (`keys.py`): offbeat / syncopated stabs, pads per chord span, house piano, pop comping (block
  4ths/8ths/push/half/whole), arps (up/down/updown/alt/pendulum, 1–2 octaves, restart at chord
  changes), techno one-note sequences (gated, accents, octave jumps), strummed guitar (barre E/A shapes,
  one note per string, down = low→high, up = top 4 strings high→low, 10–40 ms strum time, tags
  `strum`/`down`/`up`).
* Melody (`melody.py`): motif-based phrases M M2 M V / M M2 M C (antecedent–consequent), motifs per
  section kind (choruses repeat), chord tones on beats, ranges per style; vocal, synth lead, hook pluck,
  vocal chops, rap (dense, narrow, non-repeating), guitar riffs / power chords, guitar solos; doubles
  (octave 60 % / unison / octave down) of `vocal.lead`; call & response (35 % of tracks).

## Band template (`band.py`, reworked in phase 2)

Line-up: GMD live kit, electric bass, rhythm guitar (constant strum over changing chords 65 % / clean
8th-note arpeggio 35 %, which switches to strumming in choruses 60 %), second distorted guitar
(75 %: palm-muted 8ths / gallop / quarters in verses, pre-choruses and bridges; open 8ths, driving
syncopation or sustained chords in choruses), lead guitar (80 %: intro / outro riff transposed with the
chords, pentatonic licks in phrase-final bars of choruses, solo sections), piano (35 %) or organ
(25 %), lead vocal (choruses sit ~3 semitones higher), chorus vocal double (50 %), tambourine overdub in
choruses (20 %).

Form (rule-based mode; by default the form is a real song's, see "Real song forms"): intro (4|8: riff 50 % / strummed guitar 30 % / full band 20 %; drums enter after the first phrase
in 45 %) → verse (8|16) → [pre-chorus 4|8, 45 %] → chorus (8|16) → verse 2 → [pre] → chorus → solo 35 % /
bridge 30 % / bridge + solo 15 % / none 20 % → [breakdown 4|8, 25 %] → chorus → [double chorus 65 %] →
outro (riff again; final hit 60 %, ritardando 40 %). Too-long songs lose optional sections first, then
16-bar sections are halved (verses / choruses never below 8 bars); too-short songs get a third verse +
chorus.

Arrangement (explicit, `arrange_band`): verses = kit, bass, rhythm guitar, vocal (+ keys 70 %, + muted
second guitar 35 %, more in verse 2); pre-chorus adds the second guitar and keys; choruses = everything
(+ lead licks 60 %, vocal double); solo = lead guitar over the band, no vocal; breakdown = guitar,
keys, vocal, bass / drums 50 / 40 %.

Drums: GMD styles rock 8, pop 2, punk 1.5, soul / funk / country 1, blues 0.7 (tempo match sd 8 %,
backbeat filter). Section families get their own loop: verses prefer loops whose time-keeping cymbal
is the hi-hat, choruses ride / crash / open hat, bridges ride (weight x8 vs x0.25); choruses reuse the
verse loop only 15 %. Crash on chorus starts and on 60 % of later chorus phrase starts; GMD / written
fills at phrase ends. 3/4 and 6/8 use the written patterns (hi-hat verses, ride choruses) with human
timing, because the few GMD 6/8 files have an ambiguous bar phase.

Bass: verses locked to the kick (55 %) or roots on beats / syncopated roots; choruses driving root
8ths (70 %) with accents exactly on the drummer's kick hits, approach notes before chord changes;
bridges / breakdowns half notes 50 %.

Dynamics: section energy rises with each repeat of verse / chorus (+0.05) and band velocities scale
with it (x 0.82 + 0.3·energy): mean bass + guitar velocity verse 0.73, pre 0.77, chorus 0.79, intro /
bridge / outro 0.67–0.68. Ensemble timing (60 seeds, median |t − grid_t|): drums 17.5 ms, bass 10.3,
guitar 11.2, keys 11.3, vocal 15.6 ms; tempo push 0–2.5 % in choruses (timeline.human_tempo).

## Groove MIDI Dataset use

GMD (CC BY 4.0, see LABELS.md "Sources"; data in `data/gen/gmd/`): 1998 4-bar/2-bar
4/4 beat loops + 646 fill bars from 10 drummers, quantised to a 16th (or triplet) grid with the
measured offsets and velocities kept. Used for (a) **live kits**: band always, pop 40 %, boom bap 35 %:
one loop per section family (main / chorus / bridge / pre), drawn by style (band: rock, pop, funk,
soul, punk, country, blues, …; pop: pop, rock, soul, funk, dance; boom bap: hiphop, funk, soul) and
tempo proximity (Gaussian, sd 8 %), filtered to loops with a clear backbeat and downbeat kick (884
usable); (b) **fills** (60 % of live-kit fills are performed GMD fill bars); (c) **statistics**
(`stats.json`): per-style ensemble drift (~10 ms per bar, lag-1 0.2) and per-hit jitter (~14 ms) drive
the band humaniser; per-role/per-16th mean offset and spread drive written fills in band tracks.
Bass / guitar / keys / vocals follow the drummer's per-bar mean offset (×0.7) with own bias and spread
(bass 9, guitar 11, keys 10, vocal 20 ms; estimates). Measured median |dt| of band drums: 16.5 ms.

## Pattern realism (phase 4: `harmony.py`, `variation.py`, `stagger.py`, `vocal.py`, `symcheck.py`)

Answer to the first generated-vs-real benchmark (`data/gen/bench/tracks60/FINDINGS.md`).
Every change models something players or producers do; probabilities are **estimates** unless a
source is named (no corpus with chord onsets, layer entries or vocal notes is on this machine).

```bash
$PY src/training/gen/compose/symcheck.py --seeds 16 --seed0 1000   # the benchmark's statistics from the notes (~40 s)
$PY -m pytest src/training/gen/compose/test_variation.py -q         # tests of this phase
```

* **Chord placement** (`harmony.py`): each track draws a push amount (share of anticipated changes:
  pop / band 0 / .3 / .5 / .8 with weights .2 / .25 / .3 / .25; house, dnb, hip-hop, techno lower), each
  harmonic group a *figure* over its loop: per chord on the bar line, pushed by an 8th (16th in 30 % of
  the pushes below 118 BPM and in house / hip-hop), or late on beat 3 (12 %, previous chord held across
  the bar line); 6-18 % of the groups end the loop with a passing chord on the last two beats
  (V / bVII / IV). The figure repeats with the loop; the first chord of a section stays on its bar
  line; a track with amount 0 is fully straight. Chords of less than a bar and 6/8 keep their
  placement. Chord-playing parts follow with `comp_onsets`: a hit on every chord arrival, later hits
  of the bar dropped after a push, and the push tied over the bar line (per part 60-70 %) or struck
  again on the 1. Pads hold a chord for up to 2 bars instead of striking it every bar (65 %).
* **Variation inside the groove** (`variation.py`): programmed drum patterns become 2 / 4 / 8-bar clips
  with written edits (ghost note, left-out hit, moved accent, 16th pickup before the repeat,
  percussion that only answers in the second half; kicks keep their hits, dnb edits kick and snare
  more); comping and strum rhythms become 1 / 2 / 4-bar clips (left-out, added or anticipated hit);
  template bass lines play a phrase variant every 2 / 4 / 8 bars (octave + pickup, or a gap);
  kick-following basses add their own in-between notes from a 2-bar figure (hip-hop 85 %, 808s);
  one-off ghost notes / left-out hits in hats and percussion (12-28 % of the bars per layer,
  labelled deviations); slow velocity movement on hats, percussion and sequences (periods of 3-14
  bars, depth 6-30 %); slow low-pass openings and dips on bass / chords / sequences in club music;
  hip-hop beat drops (drums out for the last beats or bar of a phrase).
* **Arrangement** (`stagger.py`, `roster.py`): around a boundary single layers enter 1-4 bars early
  (sustained ones fade in from -18 dB), enter a phrase late, leave 1-4 bars early or ring on; a drop
  keeps kick, bass and snare on its first downbeat. Build-ups always have a sustained layer. Club
  breaks, intros and outros are fuller (bass in 30-45 % of the breaks, low-passed; hats / shaker /
  percussion more often; pads and chords in DJ intros). Band: instruments rest and enter inside
  sections (second guitar or keys on the repeat, rhythm guitar out for half a verse, late bass,
  bridge without drums, overdubs that answer in the second half of each phrase, a bar of rest at a
  phrase end, the stop before a chorus); record in `Score.meta["band_dynamics"]`.
* **Sung vocals** (`vocal.py`): note lengths from a syllable rate (verse 2.5-4.5 per second while
  singing, chorus 1.5-3.0; estimate inside the usual 2-5 per second), every bar a phrase with a
  breath, held phrase ends, a 4-bar phrase is two lines + a cadence bar; doubles 5-11 dB under the
  lead (`Layer.gain_db`). Rap and vocal chops are unchanged.
* **Techno time-keeping**: the 3-over-16 figure is no longer a closed-hat pattern (only percussion /
  rim), club percussion and rim play at 62-90 % level (`info.vel_scale`).
* **Syncopation / density** (`drums_lib.py`, `keys.py`): two-bar boom-bap and trap kicks with 16th
  doubles and ghost kicks, ghosted snares, 16th hats; syncopated piano comps (3+3+2, anticipated beat
  3); hip-hop keys also use stab figures; 16th-note strumming below 112 BPM.
* **Labels stay exact**: clip bars, phrase variants and chord-placement variants are *phases* of a
  base pattern (`name@<clip bar>:<placement signature>`), one-offs and mutes are deviations; a held
  pad bar is arranged without an onset. LABELS.md lists the new values (tag `push`, `info.vel_lfo`).

## Tension devices (phase 5: `tension.py`, `tension_recipes.py`, `tension_tools.py`, `tension_drums.py`)

Why: the pattern model's tension target is computed from the labels, and pop / hip-hop / band
tracks carried almost no tension material (bars with tension 9-10 % against 33-41 % in club
tracks, no span longer than a one-bar fill in hip-hop and band). So the model stayed flat on real
songs. These modules write what arrangers, producers and bands do before a chorus or hook, and
label every device exactly (`tension_device` events, LABELS.md "Tension devices"). Club genres are
untouched (bit-identical scores and labels for the same seed).

```bash
$PY src/training/gen/compose/tension_check.py --seeds 84 --out data/gen/c5_tension/check   # before / after, no render (~50 s)
$PY src/training/gen/compose/tension_check.py --set <generated set> --out <dir>                          # a rendered set
$PY -m pytest src/training/gen/compose/test_tension.py -q        # PMGEN_TENSION_SEEDS=200 for a wide sweep
PMGEN_TENSION=off $PY src/training/gen/generate.py --out <dir> ...   # A/B set without the devices
```

**How it works.** `tension.plan` runs before the time grid (only the band's ritardando needs
that), `tension.apply` after all generators and before the humaniser. It walks the section
boundaries; each gets **one recipe** (`tension_recipes.py`) plus a few possible add-ons, so
devices do not all stack. Recipes are built from tools that edit the planned notes and keep the
bookkeeping exact: velocity ramps scale what the generators wrote, stops are `omit` deviations
with ringing notes shortened, strips take layers out of the arrangement, builds are patterns of
their own (`tbuild:*`, like the club roll) or `fill` deviations, automation goes through
`ctx.gradual`. The devices draw from their own random stream (`[seed, 2]`): form, key, tempo,
arrangement and base patterns of a seed are the same with and without them (humanised timing /
velocity and the layer gains differ, they are drawn afterwards from the main stream).

| genre | device | real practice it models | how often (share of chorus / hook entries unless noted) |
|---|---|---|---|
| band | `crescendo` 2-16 bars + drum texture (floor-tom 8ths / snare on all four / open hi-hat), add-ons bass walk-up 35 %, vocal line climbing 25 %, 2-bar fill 25 %, cymbal swell 20 %, stop on the last beat 12 % | the pre-chorus lift; the long build of a bridge into the last chorus | 32 % |
| band | `build_fill` over 2 (70 %) or 4 bars | the long fill into a chorus | 16 % (+ add-on above) |
| band | `stop`: last beat 25 % / half bar 40 % / bar 35 %; drums go on alone 35 %, voice goes on 50 % | stops before the chorus | 10 % new + the 30 % `band_dynamics` already wrote (now labelled) |
| band | `tacet` 1-2 bars | drums drop out, back in on the chorus | 8 % (+ stripped last chorus / bridge without drums from `band_dynamics`, labelled) |
| band | `swell` / `cymbal_swell` 1-2 bars | held guitar or organ chord fading in, mallet swell | 14 %, and 14 % of the other transitions |
| band | `halftime` bridge | half-time, back to full time in the chorus | 15 % of the bridges before a chorus |
| band | `ritardando` 1-2 bars (−6…−22 %, half with a held last beat) | slowing down into the last chorus | 7 % of the tracks |
| pop | `thin` + `snare_build` (+ riser 30 %) | pre-chorus thinning (kick on every beat only, or no kick and bass), then the build | 22 % |
| pop | `snare_build` 1 / 2 / 4 bars (live kit: `build_fill`) | snare build 8ths → 16ths | 14 % |
| pop | `riser` / `reverse` 2-8 bars | risers and reverse swells, used sparingly | 12 % (+ add-ons) |
| pop | `filter_open` 4-8 bars on pads / keys / guitar | filter opening through the pre-chorus | 10 % (+ 15 % add-on under a build) |
| pop | `stop` beat / half bar / bar; one-beat hole after a build 12 % | the silence before the chorus | 10 % |
| pop | `vocal_climb` + `crescendo` 2-4 bars (+ bass walk-up 30 %) | vocal line climbing into the chorus | 12 % |
| pop | `breakdown_chorus` | last chorus starts without drums and bass, full again in its middle | 18 % of the last choruses (≥ 8 bars) |
| hip-hop | `beat_cut` beat / half bar / bar, 808 out too in 70 % | the beat drops out before the hook | 20 % trap, 24 % boom bap (+ the `mutes` already written, labelled) |
| hip-hop | `hat_roll` 2 or 4 beats, `slide_808` add-on 35 % | trap hi-hat accelerating into the bar line, 808 slide up | 20 % (trap) |
| hip-hop | `riser` / `reverse` 1-4 bars | riser / reverse effect into the hook | 16 % trap, 7 % boom bap |
| hip-hop | `strip` 2-4 bars | verse end with drums and voice only | 8 % / 13 % |
| hip-hop | `underwater` 1-2 bars | low-pass closing on the beat, open on the hook | 6 % / 8 % |
| hip-hop | `tag_stop` half bar / bar | everything but the voice stops | 4 % / 8 % |
| pop, hip-hop | `filter_open` over the intro | filtered intro opening into the first verse | 8 % / 20 % of the intros ≥ 4 bars |
| pop, band | key lift +2 (60 %) / +1 semitones | last chorus a step higher | 4 % / 5 % of the last choruses ≥ 8 bars |

Nothing new at 20 % (band, pop), 26 % (trap), 40 % (boom bap) of the chorus / hook entries; after
a pre-chorus and before the last chorus that share is × 0.35, and a device may then span the whole
pre-chorus (80 %) or the whole bridge (band 45 %, pop 40 %, up to 16 bars). Transitions that do not
lead into a chorus get a small device in 14 % (band, pop) / 8 % (hip-hop). In trap all bar counts
are doubled (it is counted at double time).

**Where the numbers come from.**
* Corpus on this machine: the 572 usable Harmonix skeletons (`forms/skeletons.json`): a chorus
  entry follows a pre-chorus in 29 % (pop), 13 % (hip-hop), 17 % (band) of the cases, a bridge in
  18 / 12 / 14 %; pre-choruses are 4 or 8 bars in 72 % (pop). The 647 4/4 fills of the Groove MIDI
  Dataset (`gmd/raw/groove/info.csv`, duration × tempo): 1 bar 77 %, 2 bars 17 %, 3-4 bars 3 %,
  longer 1 % (rock / pop / punk / country only: 74 / 19 / 4 / 1 %). These fix the lengths (1-bar
  fills stay the rule; 2 bars are common, 4 rare; lifts are 4 or 8 bars) and why "none" is rarer
  after a pre-chorus.
* Literature checked on the live page (2026-12-20): Chris Dalla Riva, "The Death of the Key
  Change", https://tedium.co/2022/11/09/the-death-of-the-key-change/ — 23 % of the Billboard
  number-one hits 1958-1990 were in more than one key, 52 % of those changes were the half- or
  whole-step lift near the end (≈ 12 % of the hits), one number-one hit of the 2010s had a key
  change. The key-lift rate (4-5 %) sits between the old and the present practice.
* Everything else (which device how often, add-on rates, the strength bases) is an **estimate**
  from arranging / production practice: no corpus here annotates crescendos, stops, risers or
  filter moves. The knobs are `MAIN`, `MINOR_P`, `NONE_SCALE_PRE`, `LONG_BUILD_P` in
  `tension_recipes.py` and `BASE` in `tension.py`.

**Not written** (would need more than note edits): band "pushes" (the whole band anticipating the
chorus downbeat; chord pushes still never cross a section start), guitar feedback as a sound (the
`swell` is a level ramp on a held chord), post-chorus energy steps (a release, not tension), a
tension device taken from the real song the form comes from.

**Renderer.** Everything uses what `render/` honours already (velocities, `gain_db` and `cutoff`
automation on any layer, long fx notes, tied notes for the 808 glide). Missing for more realism:
a reverse-cymbal / reverse-reverb sound (the `reverse` device uses the noise sweep), a real
cymbal-swell articulation (soft 16th strokes on the crash sample are used), pitch-bend automation
(808 slides rely on the preset's glide between tied notes; presets without glide jump).

## Scenario controls (phase 6: `scenario.py`, `sc_*.py`, `scenario_pairs.py`, `scenario_tools.py`)

Why: the training data is ours to shape. The loop is generate → train → test on unseen generated
music → analyse the errors by situation → generate more of the hard situations → retrain. This
is the generator side: ask for tracks that contain given situations (also negatives and decoys),
have the choice recorded so test sets can be stratified, and compose minimal pairs.

```bash
PY=data/.tools/venv/bin/python
$PY src/training/gen/generate.py --out <dir> --genres all --per-genre 20 --workers 4 --scenario spec.json   # a batch
$PY src/training/gen/compose/scenario_stats.py --spec spec.json --seeds 20 [--genres house,pop] [--out report.md]   # what a spec gives, no render
$PY src/training/gen/compose/scenario_stats.py --set <dir>          # the same from a generated set
$PY src/training/gen/compose/scenario_stats.py --catalogue          # the table below
$PY src/training/gen/compose/pair_check.py --set <dir>              # diff all <id>_a / <id>_b pairs
$PY -m pytest src/training/gen/compose/test_scenario.py -q          # PMGEN_SCENARIO_SEEDS=12 for a wide sweep
```

### Interface

```python
compose(genre, seed, scenario=None, variant=None)
compose("house", 7, scenario={"scenarios": {"fakeout_drop": 1.0, "decoy_filter": 0.5}})
compose("pop", 7, scenario="spec.json")             # a spec file (what generate.py --scenario passes)
compose("pop", 7, scenario=["hat_only_switch"])      # short form: every name with weight 1
```

Spec (JSON object, every key optional):

| key | meaning |
|---|---|
| `scenarios` | `{name: weight}`; weight 0..1 = probability that a track gets the scenario (1 always, 0 never). One independent draw per name from the stream `[seed, 3]`, so the choice is a pure function of the track seed |
| `by_genre` | `{genre: {name: weight}}` overrides for one genre |
| `max_per_track` | at most this many scenarios in one track (default 3; weight-1 names first, the rest drawn) |
| `params` | `{name: {...}}` settings of a scenario: `single_device_build.device`, `acoustic_lineup.lineup`, `decoy_mix_move.bars`, `decoy_filter.bars`, `halftime_feel.bars`, `<switch>.layer` |
| `pair` | paired mode, see "Minimal pairs" |
| `note` | free text |

Without a spec nothing of this code runs: default tracks are bit-identical to before (48
fingerprints of score, labels and frame labels in `scenario_golden.json`, checked by the tests). A
spec whose weights are all 0 gives the default notes too.

**How a scenario gets into a track.** It hooks into the normal pipeline, so real song forms, the
generators and the tension recipes stay in charge of everything else:
`plan` (section list before the time grid: insert, resize, remove sections; a chorus entry can be
reserved, the tension recipes then skip it) → `warp` (beat times) → `roster` (which layers exist) →
`arrange` (which layer plays in which bar, before the generators write notes) → `apply` (note
edits after all generators and the tension devices, before the humaniser). Scenarios reserve the
bars they use, so two scenarios never edit the same bars; each draws from its own stream
`[seed, 3, crc32(name)]`.

**A request is not a guarantee.** A scenario needs a place (a build-up section, a section of 16
bars, an established pattern, two side layers ...). When a track has none, the scenario is
skipped and the reason recorded; `scenario_stats.py` shows the rate per scenario (typical: 60–100 %,
`halftime_feel` / `doubletime_feel` ≈ 25–40 %, `chord_substitution` ≈ 55 %). Scenarios of one family
often want the same place (all `outcome` scenarios want a build-up section), so ask for them with
weights below 1 rather than all at once.

**How the choice is recorded.**
* `score.json` → `meta.scenarios` = `{version, requested: {name: weight}, chosen: [names], applied:
  [occurrences], skipped: [{name, reason}], changed_form: [names]}`.
* `labels.json` → `track.scenarios` = names that are really in the track (use this to stratify);
  one event `{type: "scenario", name, family, polarity, t, t_end, bar, bar_end, bars, …}` per
  occurrence (`polarity`: `tension` = a build the model should rise on, `not_tension` = looks like
  one and is none, `neutral`). The other fields are the scenario's own numbers (`layers`, `devices`,
  `strength`, `rise_db`, `outcome` …).
* Sections a scenario shaped carry the flag `sc` plus its own (`fakeout`, `anti_drop`, `cut_build`,
  `return`, `first_build`, `second_build`, `no_build`, `static`, `drumless`).
* `generate.py` copies the spec to `<out>/scenario_spec.json` and lists the written scenarios in
  every row of `generate_log.jsonl`. Track ids and seeds are the usual ones.

### The line between tension and not-tension

The model learns this line from the labels, so it is drawn on what can be HEARD while it happens:

1. **Tension = a rise (or a hole) that is aimed at a point where something happens.** It ends on a
   phrase or section boundary, and there the thing that rose is given back (the filter is open,
   the roll stops, the stripped layers return) while something enters, switches or drops. Label:
   `tension_device` (or section state `buildup`), ending at its release point.
2. **Not tension** — the ramp carries `tension: false` and no device:
   * a rise that ends in a **plateau** (a layer brought up in the mix and left there; a new tempo);
   * a rise that **comes back the way it went** with its peak inside a phrase (a swell);
   * a rise of **one layer or one parameter in the middle of a phrase** after which nothing enters,
     leaves or switches (filter play inside a groove);
   * a **fill inside a phrase** (ornament). A fill that ends a phrase or a section stays small
     tension, as before: it is how drummers announce the next phrase.
3. **Holes**: silence of half a bar or more that ends on a bar line is tension (hold, released by
   the re-entry: `pause`, the fake-out bar). One missing beat inside a bar is a deviation, not
   tension (`dropped_beat`).
4. **A build that is not paid off is still tension while it runs.** A causal model cannot know the
   outcome, so `fakeout_drop`, `cut_off_build`, `double_build` and the `b` variant of pair kind
   `decoy` are labelled as builds; only what follows differs (silence, the old groove, a second
   build). Where nothing answers the build, the device carries `release: "none"`.
5. What makes a decoy audible as such: its position in the phrase (it peaks or ends 2–4 bars into
   a phrase), its carrier (one layer or one parameter, no riser / roll / stripped drums), and its
   shape (plateau or symmetric return). Decoys never contain a riser, a roll or a stop.

Known tension-like material of DEFAULT tracks that this line would call not-tension but that the
labels cannot mark without changing default labels (reported to the lead, not changed): the club
filter rides of `variation.filter_rides` (openings at a section start that end on a plateau, dips
that re-open inside a groove) and the techno sequence filter of `fx.py` are rising `cutoff` ramps
without a release; the pattern targets count them as tension today.

### Catalogue

`tension?` is the polarity above. "pair" = usable as pair kind `scenario`.

| scenario | family | genres | tension? | real practice | how it is written | labels | pattern targets need | pair |
|---|---|---|---|---|---|---|---|---|
| `drumless_build` | build | all | tension | builds carried by pads, strings, keys or voices alone: a cappella / breakdown builds, the drumless pre-chorus of a ballad, club build-ups without a snare roll | club (and pop with a build-up section): no drum layer in the build-up section, no roll; filter opening and level rising on the pitched layers. Songs: drums and bass leave 4 or 8 bars before a chorus (`voice`: all but the voice and one harmony layer), then vocal line climbing, filter opening and crescendo on what is left | `tension_device` strip (hold) + vocal_climb / filter_open / crescendo (ramps); club: section state `buildup`, flags `drumless`; layer_leave / layer_enter of the drums | nothing new |  |
| `single_device_build` | build | hiphop, pop, band | tension | a chorus entry prepared by one thing only: just a riser, just a filter opening, just the band getting louder, just a snare build, just a stop | one device (param `device`: riser, filter_open, crescendo, snare_build, stop, vocal_climb; default random) over the last 2-8 bars before a chorus; the one-bar fill and the sweep that would lead in are removed | one `tension_device` (+ its gradual events) | nothing new | yes |
| `stacked_build` | build | hiphop, pop, band | tension | the big pre-chorus of a pop production: riser, filter opening, snare build, bass walk-up, climbing vocal and everybody getting louder at once | riser, filter_open, vocal_climb, snare_build, bass_climb and crescendo over the last 4 or 8 bars (whatever the line-up allows, at least three) | 3-6 overlapping `tension_device` events; `strength` of the occurrence = their noisy-or | nothing new | yes |
| `slow_build` | build | all | tension | long ramps: a filter opening over 16-32 bars into the first groove, a band that grows through a whole verse, layers that join one by one | low-pass opening on the harmony layers and velocities rising on every layer over 16 or 32 bars up to a section start; in 60 % up to three side layers enter a quarter of the span apart | `tension_device` filter_open + crescendo with `bars` 16 / 32 (full length grading); layer_enter events | nothing new |  |
| `decoy_mix_move` | decoy | all | not_tension | a mix move: a pad, guitar or keyboard is brought up in the mix during a verse or groove and stays louder | `gain_db` of one harmony layer 0 -> +4..7 dB over 4 or 8 bars starting and ending in the middle of a phrase, held to the end of the section (param `bars`) | gradual `gain_db` (rising) with `tension: false`, `scenario`; event `scenario` with `rise_db`, outcome `plateau` | skip `gradual_start` events with `tension == false` in tension.devices (they rise, but are no device) | yes |
| `decoy_swell` | decoy | all | not_tension | a crescendo that subsides again: a band or a programmed part leaning into the middle of a phrase and coming back (phrasing dynamics, not a build) | every layer gets louder and comes back over one phrase, peak in the middle of the phrase: `gain_db` 0 -> +3..5 dB -> 0 and velocities x1 -> x1.15..1.3 -> x1 | per layer gradual `gain_db` and `velocity` up then down, all `tension: false`; event `scenario` with `rise_db`, `rise_factor`, `peak_bar` | skip `gradual_start` events with `tension == false` in tension.devices (they rise, but are no device); the falling half is a falling ramp without device (today: output `fade`) - probably not wanted there either | yes |
| `decoy_filter` | decoy | all | not_tension | filter play inside a groove: the producer / DJ closes the low-pass and opens it slowly without a section change following | `cutoff` of up to three harmony layers 1 -> 0.25..0.45 over 2 bars, then back to 1 over 4-16 bars; the opening ends 2 bars into a phrase (param `bars`) | gradual `cutoff` falling then rising, both `tension: false`; the occurrence spans the rising part | skip `gradual_start` events with `tension == false` in tension.devices (they rise, but are no device) | yes |
| `decoy_fill` | decoy | all | not_tension | a fill that leads nowhere: a drummer's or programmer's fill inside a phrase, the groove simply continues | a written snare / tom / kick-snare fill on the last 1-2 beats of a bar that is not the last of its phrase; no crash, no arrangement change after it | deviation `fill` (as any fill); event `scenario` with `has_fill` | nothing: fills that do not end a phrase are already ornament in tension.boundary_fills | yes |
| `fakeout_drop` | outcome | house, techno, dnb, pop | tension | the fake-out: the build-up reaches its end, everything stops for a bar, and the drop lands a bar later than the phrase promised | the build-up section is one bar longer; in that bar every layer is silent (ringing notes cut), roll, riser and filter ramps end where the silence starts | section state `buildup` (flags `fakeout`) to the drop; `tension_device` stop (hold, detail `fakeout`) over the silent bar, release = the drop; frame state `silence` in the bar; deviation `omit` | nothing new (the `build` device of the section already runs to the drop, the stop adds to it); the old frame label `tension` is 0 in the silence and must not be used | yes |
| `anti_drop` | outcome | house, techno, dnb, pop | neutral | the anti-drop / minimal drop: after the build the track gets smaller, not bigger (kick and bass alone, or pads and voice), the full groove follows 8 bars later | the section after the build-up starts with two or three layers only for 8 bars (half of a short section); it is no `drop` in the labels: state groove, energy <= 0.45, flag `anti_drop` | tension of the build-up as usual, its release at the section start; many `layer_leave`, few `layer_enter`; no `drop` event, `bars_to_drop` = -1 in the build-up | nothing new; a check that `release` does not depend on a `drop` event |  |
| `cut_off_build` | outcome | house, techno, dnb | tension | a build inside a groove that leads back to the same groove: the tease before the real break / drop | a groove or drop section of >= 16 bars is split into groove (8 or 16 bars), build-up (4 or 8 bars, mostly with roll), and the same section kind again without drop and without impact | section state `buildup` (flag `cut_build`), next section flag `return`, no `drop` event; `same_groove` = share of layers that return with their old pattern | nothing new: the build-up is tension, its end a release (small pay-off). `buildup_start.t_drop` is the section end although no drop follows |  |
| `double_build` | outcome | house, techno, dnb, pop | tension | the double build: roll and riser reach their top, start again from the bottom and only then the drop comes | a second build-up section (4 or 8 bars) follows the first, each with its own roll / riser / filter ramps | two sections with state `buildup` (flags `first_build`, `second_build`); `tension_device` carry (hold, 0.3 x share) over the second: tension does not fall to 0 at the restart | `carry` is an ordinary `tension_device` (hold); with it the release at the restart has a small salience |  |
| `drop_without_build` | outcome | house, techno, dnb, pop | neutral | the drop straight out of the break (or the chorus straight out of the verse): no roll, no riser, the full groove is simply there | the build-up section before a drop is removed; fills, sweeps, risers, early entries and rising ramps that would end on the drop are taken out | section with `drop` and flag `no_build`, `drop` event, no tension device before it (`devices_before` lists what the arrangement still stops there) | nothing new; tension must be about 0 before this drop, `release` absent, `enter` large |  |
| `swap_same_bar` | swap | all | neutral | instrumentation swaps at constant density: the piano hands over to the guitar, one percussion loop replaces another, in the same bar | in the middle of a section (on a phrase start) one or two side layers leave and as many others, which rested in the first half, enter | `layer_leave` and `layer_enter` of different layers at the same bar; event `scenario` with `enter`, `leave`, layer counts before / after | nothing new; enter and leave are separate streams, both must fire although the level stays |  |
| `staggered_entries` | swap | all | neutral | layers that come in one after another (bar by bar) at the start of a section instead of all on the one | at a section start where at least three layers (a live kit counts as one) enter together, they enter 0, 1, 2, 3 bars after the bar line | `layer_enter` events in consecutive bars; event `scenario` with `offsets` per layer. Entries inside a bar (a beat apart) are not written: `layer_enter` is defined on bar lines | nothing new; several small `enter` events instead of one big one |  |
| `acoustic_lineup` | acoustic | pop, band | neutral | drumless line-ups: singer-songwriter (strummed or picked guitar + voice), piano ballad, pads + piano | the roster is reduced to the line-up (param `lineup`: guitar_voice, piano_voice, pad_ensemble (pop only)); the instrument plays in every bar; form, harmony, vocal writing and tension recipes are the normal ones | no drum, bass or effect layer in the track; `pattern` = strumming / picking / comping clips of the instrument (pattern_switch where it changes, e.g. arpeggio -> strum in the chorus); `track.scenarios` | nothing new, but salience must work with 2-4 layers (FLOOR in salience.py makes every change small there) |  |
| `static_stretch` | static | all | neutral | long static stretches: a club groove, a vamp or a beat that runs unchanged for 32 bars and more | a groove / drop / verse section is made at least 40 bars long; from its 5th-8th bar on one block of 4, 8 or 16 bars (the chord loop) without any fill or one-off is repeated; ramps, crashes, effects, sung vocals and line-up changes inside are removed, slow hi-hat / percussion level movement is cancelled (rap goes on) | no pattern_switch, deviation, layer_enter / leave, gradual or tension event inside the span; section flag `static`; event `scenario` with `period` | nothing new; every event head must stay silent, `age` saturates |  |
| `busy_stretch` | static | all | neutral | very busy arrangements in which something changes in every bar (dense ear-candy, live remix edits) | in a 16-bar window one side layer starts or stops in every bar; in every second bar one layer leaves out its last beat | `layer_enter` / `layer_leave` in (nearly) every bar, deviation `omit`; event `scenario` with the counts | nothing new; event targets overlap (soft windows of 0.5-2 s) - check the loss handles one event per bar |  |
| `hat_only_switch` | switch | all | neutral | the smallest groove change: the hi-hat goes from 8ths to 16ths (or back) in the second half of a verse | the time-keeper (closed hat, else ride / shaker / open hat) plays straight 16ths, or 8ths when it was denser, from a phrase start to the end of its section; nothing else changes | one `pattern_switch` of that layer (facet rhythm) at a phrase start inside a section; event `scenario` with `layers`, `facets` | nothing new; expected salience is small (about 0.1) | yes |
| `bass_only_switch` | switch | all | neutral | the bass moves from a syncopated line to driving 8ths (or to quarters) while the drums stay | the bass plays 8ths (quarters when it was denser) on the notes of its old line from a phrase start on | one `pattern_switch` of that layer (facet rhythm and pitch) at a phrase start inside a section; event `scenario` with `layers`, `facets` | nothing new | yes |
| `pitch_only_switch` | switch | all | neutral | same rhythm, new notes: an arpeggio turned around, a bass figure in another order, a new voicing | one pitched layer (param `layer`) keeps every onset and plays the pitches of each bar in reverse order (a figure that is its own mirror gets every second onset an octave higher) | one `pattern_switch` of that layer (facet pitch only; rhythm ids unchanged) at a phrase start inside a section; event `scenario` with `layers`, `facets` | nothing new: counted as a switch with `PITCH_ONLY_FACTOR` 0.6 | yes |
| `groove_switch` | switch | all | neutral | a switch without any level change: the kick pattern changes (four-on-the-floor to a broken beat, another syncopation) and the hit count stays | every kick but the downbeat moves an 8th later from a phrase start to the end of the section | one `pattern_switch` of that layer (facet rhythm) at a phrase start inside a section; event `scenario` with `layers`, `facets`; density id unchanged | nothing new | yes |
| `dropped_beat` | deviation | all | neutral | a dropped beat: an edit / mute of one beat in the whole mix inside a bar (stutter cuts, tape stops) | one inner beat of a plain bar is silent in every layer; held notes are cut and struck again after the hole | deviation `omit` (+ `extra` for re-struck notes) in every layer; no tension device: the hole is shorter than a beat can build expectation and ends inside the bar; event `scenario` with `t`, `t_resume` | nothing new; one `deviation` event of high salience, no `release` | yes |
| `pause` | deviation | all | tension | a general pause inside a section: the band stops for half a bar or a bar and comes back in with the same groove | the second half or the whole of the last bar of a phrase (not of the section) is silent in every layer | deviation `omit`; `tension_device` stop (hold, detail `pause`, release `reentry`); frame state `silence` | nothing new; `release` at the re-entry, no `switch` | yes |
| `chord_substitution` | deviation | all | neutral | a one-bar chord substitution: the loop takes another chord once (bVII for I, V for IV) and returns | in one plain bar with a single chord every pitched layer but the voice is moved a whole tone (to a chord of the key where one exists); the chord track is changed with it | deviation `variation` whose facets are `pitch` only; `chords`, `bars[].chords`, `chord_per_beat` show the substitute (numeral `sub`); event `scenario` with `chord_from`, `chord_to` | nothing new (KIND_FACTOR variation 0.7) | yes |
| `two_bar_pattern` | deviation | all | neutral | variation that belongs to the pattern: a two-bar groove whose second bar always has the extra note | every second bar of a steady layer (kick, bass, snare, chords, guitar) gets the same added note for a whole section; the bars are phases of one pattern (`@...:alt`), period 2 | NO pattern_switch and NO deviation; rhythm ids alternate (`same_as_1` 0, `same_as_2` 1, `period` 2); event `scenario` over the section | nothing new; `deviation` must stay silent, `same1` falls and `same4` stays high | yes |
| `halftime_feel` | meter | all | neutral | a half-time feel for a few bars (the backbeat moves to beat 3), then back to the full-time groove | 4 or 8 bars inside a section: kick on 1, snare on 3, the cymbal in quarters, other drums rest (`half:` patterns); tempo and beat grid stay | `pattern_switch` of the drum layers into and out of `half:<role>`; no tension device (it is no bridge before a chorus); event `scenario` feel `half` | nothing new; beat / downbeat targets do not change with the feel | yes |
| `doubletime_feel` | meter | all | neutral | a double-time feel for a few bars (kick on every beat, backbeat on the off-beats), then back | 4 or 8 bars inside a section: kick on all four beats, snare / clap on every off-beat (`double:` patterns) | `pattern_switch` of kick and snare / clap into and out of `double:<role>`; event `scenario` feel `double` | nothing new | yes |
| `meter_34` | meter | pop, band | neutral | songs in 3/4 (waltz time; about 2 % of chart songs) | the template's time signature is forced to 3/4 (written drum patterns, comping and forms of that meter) | `track.time_signature` [3, 4], 3 beats per bar everywhere | nothing new |  |
| `meter_68` | meter | pop, band | neutral | songs in 6/8 (ballads, about 1-4 % of chart songs) | the template's time signature is forced to 6/8: two counted dotted-quarter beats per bar at 38-72 BPM | `track.time_signature` [6, 8], 2 counted beats per bar, tatum 6 | nothing new |  |
| `tempo_ramp` | meter | pop, band, hiphop | not_tension | a band (or a tempo automation) getting faster or slower over a few bars and staying there | from 4 bars into a section the tempo moves by +-5..10 % over 4 bars; the rest of the track keeps the new tempo | event `tempo_ramp` {bar, bar_end, rel}; `beats.t` / `beats.bpm` exact; no tension device (the ramp ends on a plateau inside a section) | nothing new for the targets (they are in seconds); the +-8 % tempo augmentation of training stacks on top |  |
| `rubato_intro` | meter | pop, band | neutral | a free-time intro: piano or guitar (and voice) without a steady pulse before the band comes in | the beat lengths of the intro (up to 8 bars) swing by +-12..25 % with held phrase ends; only one accompanying instrument and the voices play there | event `rubato` {bar, bar_end, depth}; `beats.t` exact (uneven); the other layers enter at the end of the intro | nothing new; beat targets inside the span are exact but not periodic - consider masking the beat loss there |  |

Not written, and why: entries a beat apart inside a bar (`layer_enter` is defined on bar lines; a
label that is late by up to a bar would poison the `enter` target); a riser that leads nowhere
(not a real practice); accelerando into a chorus (rare outside live recordings; the ritardando
into a last chorus exists as a tension device); half- / double-time as a tempo change (the grid
keeps its tempo, only the drum feel changes); a tension device taken from the real song a form
comes from.

### What the pattern targets need to read (complete list)

1. `tension.devices`: skip `gradual_start` events with `tension == false` (the decoys). Everything
   else of the tension target is already expressible: scenario builds are `tension_device` events
   or sections with state `buildup` — now also in club tracks (`track.tension_devices` is then not
   null: `stop` in a fake-out, `carry` in a double build, `filter_open` / `crescendo` / `strip` in
   drumless and slow builds).
2. `release`: a `tension_device` with `release: "none"` ends without a release event (pair kind
   `decoy`, variant b). Today the target puts a release wherever the curve falls.
3. `fade`: the falling half of a `decoy_swell` / `decoy_filter` is a falling ramp with
   `tension: false`; decide whether `fade` should fire there (probably not for the swell).
4. Do not use the old frame label `tension` (0 in the fake-out silence); `device_tension` and the
   section state are right.
5. Nothing new for switch / deviation / enter / leave: they use the existing events. `two_bar_pattern`
   has no event on purpose; `static_stretch` has none of any kind.
6. Stratifying a test set: `labels.track.scenarios`, the `scenario` events (span, polarity), and
   `labels.track.pair` for pairs.

### Minimal pairs

`spec["pair"] = {"kind": ..., ...}` composes two variants `a` / `b` of the same genre and seed
(`compose(..., variant="a" | "b")`) that share form, tempo, key, roster, presets, levels and
every note and automation value outside ONE span, and differ inside it in one thing:

| kind | a | b | options |
|---|---|---|---|
| `scenario` | with the scenario | without it | `name`: any catalogue entry marked "pair" (pattern switches, decoys, pause, dropped beat, fake-out, single / stacked build …), `params` |
| `device` | with one tension device | without it | songs: `device` = riser, filter_open, crescendo, snare_build, stop, vocal_climb before a chorus (default random). Club: `device` = roll, riser, sweep, hpf, or build (default: all of them) of one build-up section |
| `transition` | with everything the tension recipe wrote at one chorus entry | without | pop / hip-hop / band: PMGEN_TENSION=off for one transition |
| `join` | a layer joins at a bar | it stays out (for its run, at most 16 bars) | `layer` |
| `leave` | a layer drops out in the middle of its run | it plays on | `layer` |
| `decoy` | a build that is released into the next section | the same rise, no release: the 4 or 8 bars after it repeat the groove from before the rise; the section's own bars follow unannounced | – |
| `salience` | the big change | the same change, small | `change`: `switch` (a: hi-hat + kick + bass switch at one bar, b: the hi-hat alone) or `join` (a: all layers that enter together, b: one of them) |

* **How they stay equal.** Both variants run the same code including the edit; the variant that
  should not have it restores a snapshot taken just before (`scenario_tools.snapshot`), random
  generators are not restored, the paired edit is the last edit of the track, and the realisation
  is order-independent in paired mode: micro-timing and velocities of a bar come from a generator
  keyed by (seed, layer, bar), preset / level / pan of a layer from (seed, layer). A paired track
  is therefore NOT the default track of its seed (same form and notes plan, other humanisation).
* **Record.** `meta.pair` / `labels.track.pair` = `{id: "<genre>_<seed>_<kind>", variant, kind, what:
  {a, b}, span: {bar0, bar1, t0, t1}, target: {…event_bar, layers, devices…}, empty, note}`.
  `empty` = no place for the edit in this track: both variants are the same track (skip it).
* **Layout.** `generate.py --scenario spec.json` with a `pair` writes two folders per seed,
  `<genre>_<seed>_a` and `<genre>_<seed>_b` (same seed in both `labels.track.seed`).
* **Check.** `pair_check.py --set <dir>` (or `--genre --seed --spec`) diffs the two scores: tempo
  grid, sections, key, presets, levels, every note and every automation value outside the span
  must be equal (`hard`), label events outside it are listed (`soft`), and it says what differs
  inside. Over 31 pair kinds × 4 seeds per genre 4 of 607 pairs fail and 93 are empty (`data/gen/c6_scenarios/pair_stats.md`); failures come from an automation value that is
  held after the span and depends on the edit, or a crash on the release bar; use the tool to drop those.
* **Rendering.** Presets are in the score and equal; the renderer seeds every layer from (seed,
  layer id), so the sounds are the same. NOT sample-identical outside the span, by the renderer's
  design (render/ was not changed): the master chain normalises the loudness of the whole track
  and limits it (a different span moves the gain of everything by a fraction of a dB), layer
  levels are set from the whole stem (`levels.py`, `hit_trim_db`), and sample round-robin /
  per-note noise are drawn in note order, so a layer whose notes differ in the span continues with
  other sample variants after it. Measured on the demo pairs: see C-compose.md.
* Labels may differ slightly after the span where a label looks back (repeat flags, pattern ids
  by first appearance, and for `decoy` the `drop` state that variant b does not have).

## Known musical weaknesses

* Melodies are statistically plausible but not "composed": sung lines have syllable-like lengths and
  breaths, but no words, limited contour planning and no pickups (anacrusis) into phrases; rap is a
  random rhythmic monotone line. Chord pushes never cross a section start, and drums do not kick
  along with a push.
* Voicings: no slash chords / inversions in the bass, no sus-resolution or passing chords; the only
  key change is the lift of a last chorus (4-5 % of pop / band tracks, see "Tension devices").
* Real forms: only ~100 band and ~120 hip-hop skeletons; the music inside a section does not know
  what the real song did there (a "verse" is the generator's verse); pickups into sections are lost
  (boundaries snap to downbeats); odd bar counts are kept, odd beat counts (2/4 bars) are not; 3/4
  tracks still use the rules; no key change or tempo change taken from the song.
* Arrangement is rule-based per section kind; real productions have more ear-candy one-offs
  (reverse cymbals, vocal throws, drum breaks/stops mid-section) and more varied energy curves.
* GMD loops repeat exactly every 4 bars (+2 ms jitter) — a real drummer varies more; only 10 drummers.
* Club tracks are 2.8–5 min radio-edit shapes (extended DJ mixes are 5.5–7 min, outside the cap).
* Electronic micro-timing is perfectly quantised (or ≤1.2 ms jitter) — realistic for DAW music but
  "lazy" human-played electronic parts are absent.
* 3/4 and 6/8 support is basic (simple comping and written drum patterns, no GMD loops in those meters).
* Band: no backing vocals / harmonies, guitar solo is the generic
  motif melody at 16ths (no bends / slides), lead licks reuse one lick per section kind.

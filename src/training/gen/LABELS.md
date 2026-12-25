# Generator labels — schema `pmgen-labels/1`

Labels of a synthetic track are **exact by construction**: `gen/labels.py` derives them from the
`Score` (notes, beat grid, sections, chords, automation) and from the composer's bookkeeping
(`Score.meta["facets"]`, `Score.events`), never from audio. Code: `gen/labels.py`
(`build_labels`, `frame_labels`, `score_to_midi`, `save_score_json`); composer: `gen/compose/`
(see `compose/README.md`).

Per-track files written by `generate.py` (one directory `<genre>_<seed>/`):

| file | content |
|---|---|
| `labels.json` | `build_labels(score)` — this document |
| `frames_hx.npz` | `frame_labels(score, 22050/1024)` — train CONTRACT frame rate |
| `frames_100.npz` | `frame_labels(score, 100.0)` |
| `score.json` | `score.to_dict()` (see `gen/score.py`) |
| `score.mid` | `score_to_midi(score, path)` — type-1 MIDI with tempo map |
| `mix.flac`, `stems/<layer>.flac`, `render.json` | audio (workstream R) |

Conventions: times `t` in seconds from the start of the audio (float, rounded to 1 µs in JSON);
`sample` = `round(t * sr)` with `sr = 44100` (exact onset sample of the rendered note). Bars and
beats are 0-based indices; `beat_in_bar` is 1-based. Positions inside a bar (`pos`, `pos_beats`)
are in **counted beats** from the bar line, quantised to 1/48 beat (covers 16ths, 32nds and
triplets). The counted beat is the quarter in 4/4 and 3/4 and the dotted quarter in 6/8 (2 beats
per bar). Trap is counted at its double-time tempo (130–165 BPM) with the half-time snare on beat 3.

## The label model

* **Layer** = everything with the same timbre (one sound, one stem), id `<group>.<name>`;
  **group** = the grouping level (`drums`, `bass`, `keys`, `synth`, `guitar`, `vocal`, `fx`).
  Every drum sound is its own layer (`drums.kick`, `drums.snare`, …).
* Per layer **five independent facets**, each with a pattern id per bar:
  `rhythm` (when struck), `pitch` (what is played), `timbre` (filter / drive automation state),
  `dynamics` (accent pattern + level), `density` (number of onsets). A layer can repeat in one facet
  and change in another (a strum keeps its rhythm over new chords; a sequence keeps its notes while a
  filter opens).
* Per facet **three kinds of change**: one-off **deviation** (fill, extra hit, omitted note — the base
  pattern continues afterwards), **switch** (a new pattern from now on), **gradual** change (filter,
  level, density ramps with start and end).
* **Repetition hierarchy**: tatum / beat / bar / phrase / section with periods and phases; per layer and
  facet the repeat flags against 1, 2, 4, 8, 16 bars ago and the observed repetition period; named
  construction principles (call and response, shared rhythm, octave doubling, alternation A-B-A-B).

## `labels.json`

```jsonc
{
  "schema": "pmgen-labels/1",
  "track": {
    "genre": "house", "seed": 3, "sr": 44100, "duration_s": 244.1, "n_samples": 10765000,
    "time_signature": [4, 4], "beats_per_bar": 4, "tempo_bpm": 118.9, "tatum_per_beat": 4,
    "key": {"tonic": 3, "mode": "minor", "name": "Eb minor"}, "n_bars": 120,
    "drum_style": "house", "feel": "machine", "swing": 0.546, "live_drums": false,
    "compose_version": "pmgen-compose/1",
    "tension_devices": null          // pop / hip-hop / band: number of `tension_device` events (see "Tension devices"); null = none labelled
    // only in tracks composed with a scenario spec (see "Scenario events"; absent otherwise):
    // "scenarios": ["decoy_filter", "fakeout_drop"],   names of the scenarios that are really in the track
    // "pair": {"id": "house_001000003_join", "variant": "a", "kind": "join", "what": {"a": "...", "b": "..."},
    //          "span": {"bar0": 48, "bar1": 64, "t0": 93.1, "t1": 124.0}, "target": {...}, "empty": false, "note": ""}
  },
  "hierarchy": {"tatum_per_beat": 4, "beats_per_bar": 4, "phrase_len_per_section": [8, 8, ...]},
  "beats":     {"t": [...], "sample": [...], "beat_in_bar": [1,2,3,4,1,...], "bar": [...], "bpm": [...]},
  "downbeats": {"t": [...], "sample": [...]},
  "bars": [ {"index": 0, "t": 0.31, "t_end": 2.33, "sample": 13671, "section": 0, "bar_in_section": 0,
             "phrase": 0, "bar_in_phrase": 0, "phrase_len": 8,
             "chords": [{"pos": 0.0, "symbol": "Ebm"}], "harmony_id": 0,
             "harmony_repeat": {"same_as_1": -1, ..., "observed_period": -1}} , ...],
  "sections": [ {"index": 0, "name": "intro", "kind": "intro", "label": "A", "state": "groove",
                 "drop": false, "flags": ["dj"], "start_bar": 0, "n_bars": 16, "phrase_len": 8,
                 "harmonic_group": "A", "t_start": 0.31, "t_end": 32.6, "sample_start": 13671,
                 "sample_end": 1437660, "energy": 0.36}, ...],
  "chords": [ {"t": .., "t_end": .., "sample": .., "root": 3, "quality": "min", "symbol": "Ebm", "numeral": "i"}, ...],
  "chord_per_beat": ["Ebm", "Ebm", ...],            // symbol sounding at each beat (null = none)
  "layers": [ { "id": "drums.kick", "group": "drums", "role": "kick", "oneshot": false, "n_notes": 480,
                "active": [1, 1, 0, ...],             // per bar: layer part of the arrangement
                "facets": { "rhythm": {...}, "pitch": {...}, "timbre": {...}, "dynamics": {...}, "density": {...} },
                "info": {"style": "..."},             // generator style (composer)
                "microtiming_ms": {"mean": 0.0, "sd": 0.0}, "velocity": {"mean": 0.71, "sd": 0.04},
                "onsets": {"t": [...], "sample": [...], "grid_t": [...], "dt_ms": [...], "dur": [...],
                           "pitch": [...], "vel": [...], "bar": [...], "pos_beats": [...], "tags": [[...], ...]} }, ...],
  "groups": {"drums": {"layers": ["drums.kick", ...], "active": [1, 1, ...]}, ...},
  "events": [ {"t": .., "sample": .., "bar": .., "type": "...", ...}, ...],
  "principles": [ {"type": "call_response", "layers": ["vocal.lead", "synth.pluck"], "bars": [...], "source": "composer"}, ...]
}
```

### Sections

`kind` ∈ intro, verse, prechorus, chorus, bridge, buildup, drop, break, groove, outro (`name` is
the template's name: hook, solo, postchorus, breakdown, inst (instrumental interlude of a real song
form, kind groove) …). `label` is a structural letter: sections
with the same kind and harmonic group share it (A B A B C B …). `state` ∈ groove, breakdown, buildup,
drop (the lighting state of the section; frame labels refine it, see below). `drop` = a drop happens
at the section start (after a build-up). `flags`: `dj` (DJ-friendly staged intro / outro), `filtered`
(low-pass intro), `halftime`, `solo`, `ending` (final hit), `build_roll` (snare roll in the build); with real song forms
(pop / hip-hop / band, see `compose/README.md` "Real song forms") also `inst` (no vocals), `quiet`
(lower energy), `post` (post-chorus). Section lengths of real forms can be any number of bars ≥ 2
(7, 9, 17 …); `phrase_len` is then 4 and the last phrase of the section is shorter. Which real song
gave the form is in `score.json` → `meta.form` (`skeleton_id` = Harmonix train track id).
Sections tile the bars exactly; section 0 starts on the first downbeat (after the lead-in silence).

### Facet blocks (per layer)

Arrays have one entry per bar (`n_bars`):

| field | meaning |
|---|---|
| `id` | pattern id of the bar (int, first appearance order per layer and facet; −1 = nothing). Equal ids ⇔ equal content (see below) |
| `same_as_1/2/4/8/16` | 1 if the bar's id equals the id N bars earlier, 0 if not, −1 if undefined |
| `observed_period` | smallest lag in (1, 2, 3, 4, 6, 8, 12, 16, 32) whose bar has the same id (−1 = none) |
| `change` | `none` \| `switch` \| `deviation` \| `gradual` (see below) |
| `base` (rhythm, pitch) | composer's base pattern key in force: `"<pattern name>@<phase>…"` (null = off). The phase names the bar inside a multi-bar clip (drum clips, comping / strum clips, bass phrase variants) and, for chord-playing layers, the chord placement of the bar (`p3.5` = a pushed chord hit at beat position 3.5, `t` = tied over from the push, `a2` = added hit on a mid-bar chord arrival, `h` = held over the bar line). Bars of one pattern with different phases have different ids without being a switch or a deviation |
| `period` (rhythm) | composer's loop length of the pattern in force (bars; 0 = non-repeating, e.g. rap) |

Content keys behind the ids:
* `rhythm`: set of onset positions in the bar (1/48 beat).
* `pitch`: multiset of (position, MIDI pitch); −1 for drums and fx (no pitch content).
* `dynamics`: (position, accent class) for all onsets (accent class from tags: `accent` 2, `ghost` 0,
  else 1) + `gain_db` automation level at bar start and end (3 dB steps).
* `timbre`: `cutoff`, `hpf`, `resonance`, `drive` automation values at bar start and end (0.05 steps).
  The preset itself is constant per layer.
* `density`: the id **is** the number of distinct onset positions in the bar (−1 when inactive).

Change kinds:
* `switch`: the base pattern name differs from the last active bar's (rhythm, pitch).
* `deviation`: the composer marked the bar (`dev`: fill, extra, omit, roll, variation, ending) and its
  id differs from the id the base pattern normally has — or notes sound in a bar where the layer is not
  arranged (e.g. toms only in a fill). The pattern in force continues after the bar.
* `gradual`: the bar lies inside a gradual change of that facet (see events `gradual_start/end`).

Guarantees (tested in `test_labels.py`): equal rhythm id ⇔ equal onset grid; same base key in two
non-deviating active bars ⇒ same rhythm and pitch ids; notes only in active or deviating bars;
density id = number of onsets.

### Chord placement

Chords do not always change on the bar line: a chord can arrive an 8th or a 16th before its bar
(anticipation, "push"), on the middle of a bar (the previous chord is held across the bar line), or
a passing chord can take the last two beats of a loop. `chords[].t`, `bars[].chords[].pos`,
`chord_per_beat` and the frame labels `chord_root` / `chord_quality` give the composed harmony
exactly (a pushed chord starts at its push, `pos` e.g. 3.5 in the bar before). The chord is the
composer's harmony also where no chord-playing layer sounds (drum-only intros). The placement
figure of each harmonic group is in `score.json` → `meta.template.extra.harmony`.

### Events

All events have `t`, `sample`, `bar`, `type`; sorted by sample.

| type | extra fields | meaning |
|---|---|---|
| `section` | name, kind | section start |
| `buildup_start` | t_drop | a build-up starts; `t_drop` = time of the following drop |
| `drop` | | drop at a section start |
| `layer_enter` / `layer_leave` | layer | arrangement activity starts / ends (not for one-shot layers: crash, fx) |
| `pattern_switch` | layer, facet, from, to | base pattern name changes |
| `deviation` | layer, kinds, facets | one-off change of a bar; `facets` = facets whose id deviates |
| `gradual_start` / `gradual_end` | layer, facet, param, from, to, t_end / t_start, [device_id] | automation or note-level ramp: `param` ∈ cutoff, hpf, gain_db (automation), riser, sweep (fx intensity), roll (density, notes per bar), velocity, register (facet pitch: the notes move up, from / to = MIDI pitch). `device_id` (only when present) = `id` of the `tension_device` the ramp belongs to |
| `tempo_change` | rel | band: deliberate tempo step at a section start (relative to nominal) |
| `ritardando` | depth, [bars, fermata, release_bar] | band: tempo falls by `depth` (fraction) over the last bars of the track; with `release_bar`: over the `bars` bars before that bar (a section start), the last beat held `fermata` times as long, back in tempo on `release_bar` |
| `tension_device` | id, device, shape, t_end, bar_end, bars, strength, release, layers, has_fill, [detail, source, depth, fermata] | pop / hip-hop / band: one tension device from `t` to its release point `t_end`, see "Tension devices" |
| `key_change` | semitones, tonic, name | from this bar on everything is `semitones` higher (key lift into a last chorus); `track.key` stays the key the track starts in |
| `scenario` | name, family, polarity, t_end, bar_end, bars, … | scenario controls: one written occurrence of a requested situation, see "Scenario events" |
| `tempo_ramp` | bar_end, rel | scenario `tempo_ramp`: from `bar` to `bar_end` the tempo moves to (1 + `rel`) times the old one and stays there |
| `rubato` | bar_end, depth | scenario `rubato_intro`: free time from `bar` to `bar_end` (beat lengths swing by about ±`depth`; `beats.t` is exact) |

### Tension devices (pop, hip-hop, band)

Club tracks build tension with build-up sections (state `buildup`, rolls, risers, filters). Songs
use other means; `compose/tension*.py` writes them and labels every one as a `tension_device`
event (`track.tension_devices` = their number; club tracks have none and `null`):

| field | meaning |
|---|---|
| `t`, `bar` | start of the device (seconds; bar index). A stop can start inside its bar |
| `t_end`, `bar_end` | the **release point**: always a bar line — the chorus / hook downbeat, or the re-entry of what was taken away |
| `bars` | length in bars (fractional for holes shorter than a bar) |
| `shape` | `ramp`: tension rises from 0 at `t` to `strength` at `t_end`; `hold`: tension is at `strength` from `t` on (something is missing: a stop, a stripped arrangement) |
| `strength` | intended peak 0..1 = base of the device × length grading × jitter 0.85–1.15. Ramps: `clip(0.4 + 0.15·log2(bars), 0.4, 1)` (the grading of `pattern/tension.py`); holds: `min(1, 0.55 + 0.45·bars)` × (0.5 + 0.5 · share of the playing layers that stop; kick, snare, bass, lead vocal count double) |
| `release` | kind of the section that starts at `t_end`, `reentry` (release inside a section) or `end` |
| `layers` | layers that carry the device (for holds: the layers that fall silent). With `source: "band_dynamics"` the entry `drums.kick` stands for the whole kit |
| `has_fill` | the device contains the drum fill / roll deviations of its span (do not count them again) |
| `id` | number of the device in the track; gradual events with this `device_id` are its ramps |
| `detail`, `source` | variant (`toms`, `snare4`, `openhat`, `kick_on_every_beat`, `no_kick_no_bass`, `intro`, `full`, `drums_and_voice_go_on`); `source` = the older code that wrote it (`band_dynamics`, `mutes`) |

| `device` | shape | base | what happens in the notes | also labelled as (old vocabulary) |
|---|---|---|---|---|
| `crescendo` | ramp | 0.55 | velocities of the listed layers rise over 2–16 bars (pre-chorus lift); `detail` = drum texture of the last ≤ 4 bars: floor-tom 8ths, snare on all four, open hi-hat 8ths | gradual `velocity` per layer; texture: pattern switch `tlift:*` |
| `build_fill` | ramp | 0.5 | live kit: fill over 2 or 4 bars, 8ths → 16ths, kick on the beats | deviation `fill` in every bar; gradual `roll` + `velocity` on the snare |
| `snare_build` | ramp | 0.5 | snare / clap 8ths → 16ths (→ 32nds below 112 BPM) over 1–8 bars | pattern `tbuild:<n>`; gradual `roll` + `velocity` |
| `hat_roll` | ramp | 0.4 | trap: closed hat 8ths → 16ths → 32nds over the last 2 or 4 beats | deviation `roll`; gradual `roll` |
| `riser`, `reverse` | ramp | 0.45, 0.35 | one long note of `fx.riser` / `fx.sweep` over 1–8 bars | gradual `riser` / `sweep` |
| `filter_open` | ramp | 0.3 | low-pass opening on harmony layers (4–8 bars) or on a whole intro | gradual `cutoff` (rising), reset at the release |
| `underwater` | ramp | 0.4 | hip-hop: the beat is low-passed **down** over 1–2 bars and opens on the hook | gradual `cutoff` (falling!), reset at the release |
| `swell`, `cymbal_swell` | ramp | 0.35, 0.3 | a held chord fading in from −10…−16 dB; soft 16ths on the crash getting louder (tag `swell`) | gradual `gain_db`; gradual `velocity` |
| `bass_climb`, `vocal_climb`, `slide_808` | ramp | 0.3, 0.3, 0.25 | bass walks up four scale steps into the next root; the sung line is moved up bar by bar; the 808 jumps up tied (tag `glide`) | deviation `variation`; gradual `register` (facet pitch) |
| `ritardando` | ramp | 0.45 | band: slowing down into the last chorus (see event `ritardando`) | event `ritardando` |
| `stop`, `tag_stop` | hold | 0.6, 0.55 | silence of the listed layers from `t` (last beat, half bar or bar); `tag_stop`: everything but the voice | deviation `omit`; frame state `silence` when nothing sounds |
| `beat_cut` | hold | 0.45 | hip-hop / pop: drums (and mostly the bass) drop out for the last beat, half bar or bar | deviation `omit` |
| `tacet` | hold | 0.4 | band: drums out for 1–2 bars before a chorus; a last chorus or a bridge that starts without drums (re-entry inside the section) | deviation `omit`, or `layer_leave` / `layer_enter` |
| `strip`, `thin`, `breakdown_chorus` | hold | 0.35, 0.25, 0.35 | layers leave the arrangement: verse end with drums and voice only; pre-chorus with the kick on every beat only (or without kick and bass); last chorus starting without drums and bass | `layer_leave` / `layer_enter` (`thin`: pattern `tthin:kick4`) |
| `halftime` | hold | 0.2 | band: a bridge in half-time before a chorus | pattern switch `half:<role>` |

Devices of one transition overlap (a `thin` hold under a `snare_build`, a `stop` after a
`crescendo`: the ramps of the crescendo then end at the stop, its device runs on to the release).
`frames_*.npz` → `device_tension` is the reference curve of these events alone:
`1 − Π (1 − strength · u^1.5)` for ramps (`u` = position 0..1 in the device) and
`strength` for holds, 0 from the release frame on (`labels.device_tension`).

**What `pattern/tension.py` needs to use them** (the present definition already sees the rising
gradual events and the fills, but no hold, no `register` ramp, no `underwater`, no ritardando, and
it lets a ramp end where a stop begins instead of at the release):
1. add every `tension_device` event as a device `{t0: t, t1: t_end, amp: strength}`; shape `hold`
   = constant `amp` over the span instead of the `u^1.5` ramp;
2. skip `gradual_start` events that carry a `device_id` (their device is already counted);
3. skip fill spans that lie inside a device with `has_fill: true`;
4. keep everything else (state `buildup` sections, gradual events without `device_id`, fills).
`compose/tension_check.py` (`proposed_curve`) does exactly this and reports old against new.

Other label values of these devices: tag `swell`; pitch base keys after a key lift end their
pattern name with `^+2` / `^+1`; `score.json` → `meta.tension` (`{version, n_devices, devices}`),
`meta.mutes` (beat drop-outs `{bar, pos, layers}`), `meta.key_lift`.

### Scenario events (tracks composed with a scenario spec)

`compose/scenario.py` (see `compose/README.md` "Scenario controls": catalogue, spec, pairs) can
force situations into a track. Default tracks carry none of this. What it adds, all backwards
compatible:

* `track.scenarios` — names of the scenarios really written (stratify test sets by it);
  `track.pair` — a minimal pair's id, variant and the span in which the two variants differ.
* Event `scenario` per occurrence: `name`, `family` (build, decoy, outcome, swap, acoustic, switch,
  deviation, meter, static), `polarity` (`tension` = a build the tension target should rise on,
  `not_tension` = a rise that is no build, `neutral`), span `t` … `t_end` / `bar` … `bar_end` /
  `bars`, and the scenario's own numbers (`layers`, `devices`, `strength`, `rise_db`, `rise_factor`,
  `outcome`, `offsets`, `period`, `chord_from` / `chord_to`, `t_resume` …).
* `gradual_start` / `gradual_end` may carry **`tension: false`** and `scenario: <name>`: the ramp
  rises (or falls) but is no tension device (a mix move, a swell that subsides, filter play inside
  a groove). Ramps without the field are as before.
* `tension_device`: new device `carry` (hold, base 0.3: what is left of a first build while a
  second one starts); `detail` values `fakeout`, `pause`, `drumless`, `double_build`; **`release:
  "none"`** = the device ends and nothing answers it (pair kind `decoy`, variant b). Club tracks
  with a scenario can have devices (`track.tension_devices` is then a number).
* Section `flags`: `sc` (shaped by a scenario) with `fakeout`, `anti_drop`, `cut_build`, `return`,
  `first_build`, `second_build`, `no_build`, `static`, `drumless`, `late_entry`. An `anti_drop`
  section has `drop: false`, state `groove`. `buildup_start.t_drop` is the end of the build-up
  section also where no drop follows (`cut_build`, `first_build`).
* Base keys: a switch written by a scenario renames the pattern `<old>~<tag>` (`~e8`, `~s16`,
  `~q4`, `~inv`, `~sh`), `half:<role>` / `double:<role>` are the feel patterns, and `@…:alt` is the
  second bar of a two-bar pattern (a phase, no switch). A chord substitution has numeral `sub`.

### Principles

`source: "composer"` = intended by the composer; `source: "notes"` = found in the notes.
* `call_response` (composer): layer 1 plays the first half of each phrase, layer 2 answers in the second half.
* `octave_doubling` / `unison_doubling` (composer, `shift` semitones) and `octave_doubling` (notes:
  same positions, all pitches ±12/±24).
* `shared_rhythm` (notes): all onsets (≥ 2) of layer 1 coincide with onsets of layer 2 and cover
  ≥ 80 % of them, in ≥ 4 bars (e.g. bass follows the kick).
* `alternation` (notes): the rhythm alternates A-B-A-B for ≥ 5 bars.

### Notes / onsets

`onsets` lists every note of the layer (sorted by time) with `t`, exact `sample`, nominal `grid_t`,
micro-timing `dt_ms = (t − grid_t)·1000` (swing + humanisation + strum offsets), `dur` (s), MIDI
`pitch` (General-MIDI drum notes for drums), velocity `vel` 0..1, `bar`, `pos_beats` and `tags`
(`accent`, `ghost`, `fill`, `extra`, `omit`, `roll`, `variation`, `ending`, `strum`, `down`, `up`, `push`
(the hit that plays an anticipated chord), `glide`, `riser`, `sweep`, `impact`, `downlifter`, `swell`
(cymbal swell stroke)).

Layer `info` (generator style) can also carry: `vel_lfo` `{period_bars, depth, phase}` (slow level
movement applied to the velocities: `vel × (1 + depth·sin(2π·bar_position / period_bars + phase))`),
`vel_scale` (level of club percussion), `hold` (pad holds its chords), `tie_push`, `var_cycle` /
`var_kind` (bass phrase variant), `extras` (the bass's own notes between kick hits). Band tracks list
their line-up changes inside sections in `score.json` → `meta.band_dynamics`
(`{layer, bars: [from, to), what}`; `drums.kick` stands for the whole kit). A layer that is arranged
in a bar can have no onset there (a held pad, a silent bar of a percussion clip): `active` = 1,
rhythm id −1.

## Frame labels (`frames_hx.npz`, `frames_100.npz`)

Frame `i` ↔ time `i / fps`. Length: for fps = 22050/1024 exactly as `train/features.py`:
`T = 1 + n_samples_22050 // 1024` with `n_samples_22050 = ceil(n_samples_44100 / 2)` and
`n_samples_44100 = round(duration_s · 44100)`; for other fps `T = 1 + floor(duration_s · fps)`.

| key | dtype / shape | meaning |
|---|---|---|
| `fps`, `bpm` | float64 scalar | frame rate, nominal tempo |
| `genre` | str scalar | genre key |
| `beat`, `downbeat` | uint8 (T) | 1 at the frame nearest to each beat / downbeat (`round(t·fps)`) |
| `boundary` | uint8 (T) | 1 at the frame nearest to each section start except the first |
| `state` | uint8 (T) | 0 groove, 1 breakdown, 2 buildup, 3 drop, 4 silence (CONTRACT) |
| `tension` | float32 (T) | build-ups: linear ramp to 1 at the drop (`linspace(0,1,n,endpoint=False)+1/n`), else 0 |
| `bars_to_drop` | float32 (T) | in build-ups followed by a drop: bars until the drop (fractional, from the beat grid, capped at 16), else −1 |
| `section_energy` | float32 (T) | intended energy of the section (0..1; 0 in silence) |
| `device_tension` | float32 (T) | reference curve of the `tension_device` events (see "Tension devices"; all 0 in club tracks). The older `tension` key is unchanged |
| `beat_phase`, `bar_phase`, `phrase_phase`, `section_phase` | float32 (T) | position 0..1 inside the current beat / bar / phrase / section |
| `bar_index` | int32 (T) | bar of the frame (−1 outside the grid) |
| `section_id` | int16 (T) | section index (−1 outside) |
| `chord_root`, `chord_quality` | int8 (T) | root pitch class / index into `chord_qualities` (−1 = none) |
| `layer_ids`, `group_ids` | str (L), (G) | row names |
| `layer_active`, `group_active` | uint8 (L,T), (G,T) | sounding (note between t and t + dur) |
| `layer_onset` | uint8 (L,T) | onset impulses per layer |
| `n_active_layers` | uint8 (T) | number of sounding layers |
| `facet_switch` | uint8 (L,T) | bitmask impulse at the bar start of a switch (1 rhythm, 2 pitch, 4 timbre, 8 dynamics, 16 density; order in `facet_names`) |
| `facet_deviation` | uint8 (L,T) | bitmask over the frames of a deviating bar |
| `facet_gradual` | uint8 (L,T) | bitmask while a gradual change of that facet runs |

State rules: a frame belongs to the section containing its time `i/fps`. `breakdown` / `buildup` from
the section state; `drop` = the first 4 bars (`DROP_BARS`, as in `train/labels.py`) of a section with
`drop = true`, then groove; `silence` (4) where no note sounds (note end + 0.25 s release allowance),
which overrides everything (lead-in, end tail, full stops). Tension and bars_to_drop are 0 / −1 in
silence.

## MIDI (`score.mid`)

Type 1, 480 ticks per quarter. Track 0: time signature, key, section markers and one tempo event per
counted beat (human tempo drift is exact). Tick 0 = time 0: the first bar of the file is a pre-roll whose
tempo makes it last exactly the lead-in silence, so the first downbeat is bar 2. One track per layer
(name = layer id); drums on channel 10 with General-MIDI drum notes, other layers on their own
channel with a GM program per role. Note times include micro-timing; automation is not exported.
Writer: `gen/compose/midi.py` (no dependencies).

## Sources

* **Groove MIDI Dataset** (Magenta / Google LLC), https://magenta.tensorflow.org/datasets/groove —
  "The dataset is made available by Google LLC under a Creative Commons Attribution 4.0 International
  (CC BY 4.0) License." (checked on the live page 2026-12-19; licence https://creativecommons.org/licenses/by/4.0/).
  Attribution: Jon Gillick, Adam Roberts, Jesse Engel, Douglas Eck, David Bamman, "Learning to Groove
  with Inverse Sequence Transformations", ICML 2019. Used for performed drum loops, fills and
  micro-timing / velocity statistics (`data/gen/gmd/`, details in `gmd/SOURCE.md`).
* Template statistics (no data redistributed): see `compose/README.md`.

## Versioning

`schema` changes when a field changes meaning or is removed (`pmgen-labels/2` …); new fields may be
added within a version. The composer version is in `track.compose_version`.

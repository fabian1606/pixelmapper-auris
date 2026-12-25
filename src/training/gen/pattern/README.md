# Pattern model (workstream M)

A causal model that reports how the **behaviour** of music changes — never which
instrument does it — trained on the 504 generated tracks (exact labels), plus a
viewer in which the user judges its output on real music. There is no ground
truth on real music for these tasks; the user's judgements in the viewer are the
first real labels.

## Targets (`common.py`, `targets.py`, `salience.py`, `tension.py`)

| output | kind | meaning | allowed delay |
|---|---|---|---|
| `switch` (+ `sal.switch`) | event + salience | the repeating pattern changes to a different one | −0.15 … +2.0 s |
| `deviation` | event + salience | one bar departs from the pattern and returns (fill, roll, extra / omitted notes) | … +1.5 s from its first deviating note |
| `enter` / `leave` | event + salience | something joins / drops out | +0.5 s / +2.0 s |
| `release` | event + salience | tension collapses (drop, end of a riser or fill); salience = tension before | +0.5 s |
| `tension` | curve 0..1 | rises while something builds (formula in `tension.py`) | – |
| `fade` | per frame | a falling ramp runs (fade-out, filter closing) | – |
| `same1`, `same4` | curve per bar | audible share of the bar that repeats the bar 1 / 4 bars ago | end of the bar |
| `age` | curve per bar | bars since the last change of salience ≥ 0.2 (cap 16) | – |
| `beat`, `downbeat`, `boundary`, `state.*` (5), `energy` | context | grid, section change, coarse song state, intended energy | as in the probe |

Decisions:
* **Instrument-agnostic.** All layers that change in the same bar are ONE event; its
  **salience** is the audible share of the music that changed (`salience.py`: role
  prominence prior × velocity of the changing layers / everything playing around the bar
  line). Changes below 0.08 (one extra hi-hat hit) are not events.
* **Two streams enter / leave** instead of one signed "fuller / thinner" stream: at
  section changes something often joins while something else drops out; a signed
  stream would cancel exactly the biggest moments.
* **Established patterns.** A switch counts when the old pattern ran in the two bars
  before and the new one stays in the next bar; layers without a repeating pattern
  (rhythm period 0) cannot switch. A deviation needs the layer to have played the bar before.
* **Gradual changes are merged into tension**: 87 % of the labels' gradual events rise
  (filter opening, riser, roll, level up) and are tension devices; the falling 13 %
  are the separate `fade` output. Start / end of a ramp = tension leaving 0 / `release`.
* **Soft event targets** (`targets.soft_events`): 1 at the true time, decaying to 0.2 at
  the allowed delay — a causal model cannot know a drop-out before the expected notes are missing.
* Not predicted: verse / chorus names (not audible causally from a 60 s window in a
  generalisable way; energy + state cover the lighting need), "release in N bars"
  (the tension ramp encodes progress, not absolute bars; realistic only for 4 / 8 / 16-bar builds).

## Model and training (`pattern_model.py`, `pattern_loss.py`, `pattern_data.py`, `train_pattern.py`)

Trunk of the live model (`train/model.py`, "small", 0.30 M parameters, 59.5 s receptive
field, strictly causal), one 24-channel head. 10 000 steps, batch 16 × 1024–2048 frames,
AdamW 2e-3, cosine; tempo augmentation ±8 %; final weights (no checkpoint selection).

| run | data |
|---|---|
| `gen-a` | generated train split only |
| `mix-b` | from gen-a; every batch 8 Harmonix chunks (beat / downbeat / boundary loss only) + 8 generated chunks (all heads) |
| `real-c` | from gen-a; Harmonix only — control: what the new heads forget without generated batches |
| `look-d` | generated only, labels delayed by 21 frames (1 s look-ahead) — diagnostic upper bound |

## Commands (repo root)

```bash
PY=data/.tools/venv/bin/python; P=src/training/gen/pattern
$PY $P/build_targets.py                      # targets of all generated tracks (resumable)
$PY $P/tension_report.py                     # tension material per genre + example curves
nohup bash $P/run_all.sh > data/gen/logs/pattern-queue.log 2>&1 &   # all runs + eval (resumable)
$PY $P/eval_pattern.py --name mix-b          # in-domain metrics with chance levels, Harmonix grid F, thresholds
$PY $P/real_tracks.py                        # real track list + mels (8 recordings, 102 FMA, analyzer FMA)
$PY $P/infer.py --name mix-b --gen-test      # per-frame probabilities -> real/pred/mix-b/
$PY $P/real_checks.py --run mix-b            # light marks, analyzer agreement, plausibility
$PY $P/build_view.py --run mix-b             # viewer data + page (bun bundles viewer/src/*.ts)
nohup $PY $P/serve.py > data/gen/logs/pattern-serve.log 2>&1 &      # http://127.0.0.1:4190/gen/pattern/view/
PATTERN_VIEW_FEEDBACK=clean bun $P/viewer/check_view.ts /tmp/shots 01-techno     # headless page check
$PY $P/score_feedback.py --runs gen-a mix-b  # score model versions against the user's judgements
$PY -m pytest $P -q
```

## Viewer and feedback

`serve.py` serves `data/` with HTTP Range (seeking) and stores
judgements in `data/gen/pattern/feedback/<track>.json` (format and
scoring rules: `feedback.py`). The page decodes events from the per-frame
probabilities itself (`viewer/src/decode.ts` = `decode.py`), so the sensitivity
sliders work without the server.

## Needed changes outside this folder (not made)

* Generator: keep per-layer loudness per bar (or stems) for the 504-track set — salience
  currently uses a role prior, not measured audibility.
* Composer: tension devices for pop / hip-hop / band are almost only one-bar fills
  (see report/tension.md): explicit pre-chorus lifts, crescendos, stops / pushes before
  a chorus, drum build fills over 2–4 bars, vocal / guitar pick-ups would need to be written and labelled.

## Round 2 (2026-12-20): composer tension devices, measured salience, robustness

* `tension.py` reads every `tension_device` event as the composer specifies (amp = strength, `hold` = constant, span to
  the release point; gradual events with `device_id` and fills inside `has_fill` devices are not counted again). The device
  part equals `gen.labels.device_tension` (test + max difference 0 on the 18 c5_tension tracks). Drum fills count as tension
  only in the last bar of a phrase or section; a trap hi-hat roll inside a phrase is a deviation, not tension.
* Salience from measured loudness: `generate.py` writes `layer_levels.npz` (per layer and bar: `rms_db`, `peak_db`, `share`);
  weight = `10 ** (0.03 * (rms_db + peak_db) / 2)` (`salience.bar_weights`). Sets without the file use the role prior.
* Sets: `PATTERN_SET=v1|v3` (common.GEN_SETS); v3 = `data/gen/tracks_v3`, cache `gen/pattern/cache/tracks_v3`,
  targets `gen/pattern/targets_v3`. Same track ids and split as v1.
* Robustness: `train_pattern.py --augment` (train/augment.py MicAugment on every chunk) and `--agc` (agc.py = batch version
  of features.StreamingAGC, tested equal; applied in training, eval and inference, so no per-file gain).
* Runs: `run_v3.sh` (v3-gen, v3-mix, v3-mix-long; v3-base was stopped unfinished). Chosen: v3-mix-long.
* `eval_pattern.py --cross` evaluates an old run on the active set (eval_<set>.json); `calibrate_real.py` rate-matches thresholds.
* Viewer: `build_view.py --runs v3-mix-long gen-a mix-b` (first = default); run selector in the page.

## Round 3 A: Review mode

| file | purpose |
|---|---|
| `review_rules.py` | question types (tension, release, switch, deviation, enter, leave, salience pair, light) and what a model answers at a spot |
| `review_candidates.py` | candidate spots on the real pool (188 tracks) from all runs: disagreement, uncertainty, random frame |
| `review_split.py` | split of the pool by SONG into train and held-out test (made once); `assert_trainable` refuses test songs |
| `review_store.py` | five-minute session (20 % random from test songs, rest by information gain from train songs), append-only answers, statistics |
| `review_foundation.py` | the two-hour session: plan, 8 blocks, test items fixed, train items re-selected per block, repeats, resumable |
| `review_tap.py` | tap-along takes (raw key events, lag), curve, scoring of a model against a curve |
| `import_marks.py` | his existing light marks -> the same store with provenance |
| `score_review.py` | every run against his answers / taps (test songs = yardstick), consistency, light-question regression, disagreement list |
| `viewer/review.html`, `viewer/src/review*.ts` | the page; `viewer/check_review.ts`, `viewer/check_foundation.ts` headless runs (test server only) |

```bash
$PY $P/review_candidates.py --runs v3-mix-long gen-a mix-b v3-gen v3-mix      # first = best
$PY $P/review_split.py                                                         # shows the song split (made once)
$PY $P/review_foundation.py --prepare                                          # plan; refuses once a session has started
$PY $P/import_marks.py --runs v3-mix-long gen-a mix-b v3-gen v3-mix
$PY $P/score_review.py --runs v3-mix-long gen-a mix-b v3-gen v3-mix            # after he has answered
# page checks, never on the real folder:
$PY $P/review_foundation.py --prepare --feedback-dir /tmp/fb && $PY $P/serve.py --port 4191 --feedback-dir /tmp/fb &
bun $P/viewer/check_foundation.ts /tmp/shots     # whole session at 16x, about 5 minutes
```

## Round 4: causal cues, cue policy, external yardsticks

* `decode.stream_events` — the causal replay: first qualifying peak, confirmed one frame later, 1 s same-type
  cooldown, timestamped at its emission (never back-dated), prefix invariant (tested). `decode.cue_counts` counts
  distinct cues one-to-one (unique references hit, redundant triggers, signed delays). `real_checks.py` now uses both
  (±1 beat); `causal_checks.py` prints the old numbers (offline picker, many-to-one, ±1 bar) next to the new ones.
* `cue_policy.py` — one cue stream at a fixed budget: salience gate 0.3 on enter / release vs shared cooldown vs a
  threshold-only control, offsets fitted on the generated val split, measured on test. `metrics_core.event_counts` keeps the
  predicted salience of unmatched detections (`precision_by_predicted_salience`).
* `harmonix_sections.py` — Harmonix VALIDATION section starts hit within ±1 bar at matched cues per minute (boundary head /
  four pattern heads / combined) against bar-shifted cues. The Harmonix test split is not touched by this script.
* `review_candidates.py` freezes the reference (`review/reference.json`) and samples uniformly from its distinct cues for
  the light questions; `review_foundation.py` puts 20 of the 30 test light questions on those cues, 10 on random bars.
* `train_pattern.py --grid-real-only` (J5): grid loss from the real rows of mixed batches only.

```bash
$PY $P/causal_checks.py --runs v3-mix-long v3-mix mix-b gen-a
$PY $P/infer.py --name v3-mix-long --gen-val && $PY $P/cue_policy.py --run v3-mix-long
$PY $P/harmonix_sections.py --runs v3-mix-long v3-mix mix-b gen-a
```


## Round 4 target decisions (composer's scenario controls; documented here because the model learns them)

1. `gradual_start` events with `tension: false` (decoys: mix move, swell that subsides, filter play inside a groove) are
   no tension device, and their falling half is no `fade` (it returns the way it went). — applied, tested.
2. A `tension_device` with `release: "none"` ends without a `release` event. — applied (`tension.answered_releases`), tested.
3. Club tracks with `tension_device` events (stop, carry, filter_open, crescendo, strip) need nothing new: every
   `tension_device` is read generically; a club build is a `buildup` section AND, when the composer adds one, a device
   (noisy-or, the same as the composer's `proposed_curve`).
4. The old frame label `tension` is not used anywhere (only `state` and `section_energy` from frames_hx). — confirmed.
5. Omitted notes: an `omit` deviation is placed where the hole really starts — the `scenario` event (`dropped_beat`,
   `pause`) or the hold device (`stop`, `tag_stop`, `beat_cut`, `tacet`) of that bar — instead of the bar line. — applied, tested.
6. Small changes: with measured loudness (layer_levels.npz) a hat-only switch gets salience 0.10–0.13 (an event, small
   marker); with the role prior it fell below the floor. A same-bar swap of side layers lands at 0.0 / 0.08 in the demo
   track. Floor stays 0.08: below it a change is inaudible in the mix; small events are kept and the cue policy gates them.
7. Unpaid builds: a build is tension while it runs, whatever follows (a causal model cannot know the outcome). Its
   RELEASE exists only where the music answers: no release at the start of a section flagged `return`, `second_build`,
   `late_entry`, where a device with `release: "none"` ends, or where a hold device (stop, fake-out bar) begins and carries
   the tension on to its own release — unless a `drop` or an answered device ends there. (Release salience stays the
   tension level before the fall.) — applied, tested. Effect on the default v3 targets: releases unchanged; 14 of 89 pop
   and 14 of 220 hip-hop deviation times move to the start of their hole. The frozen runs were trained on the old targets;
   the next training run must rebuild `targets_v3` (`build_targets.py --force`).
8. Club filter rides / techno sequence filter (rising ramps without a release point): NOT changed. Delft development half:
   only 42 % of v3-mix-long's Tension episodes lie in an expert build and 23 % of the others end at an expert mark — the
   rides plausibly produce tension that leads nowhere — but the user judged this Tension "perfect" on real techno. Deciding
   needs one training run with rides excluded, compared on the Delft development half AND against the frozen Tension curves
   on his recordings (`regression_check.py`). Training is paused; open.

Material checks: `scenario_diag.py` (demo batch and pairs as test material) → report/scenarios_<run>.md,
report/scenario_verdicts.md. dnb "reese" label bug: 33 of 84 dnb tracks in tracks_v3 (bass.main, style reese), 1 166 bars
where one rhythm key has another onset grid (1 120 differ from the bar before). Switch / deviation targets are built from base
keys and composer events, so they get no false events from it; the change is simply unlabelled (no switch or deviation where
the bass varies bar to bar). `same1` / `age` use pattern ids and see the variation.

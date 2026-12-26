# How the model came about

Eight days, 18 to 25 December 2026. Guiding ideas and decisions by the author, methods, code and experiments mostly by AI agents; who contributed what is described in
[section 11 of the paper](PAPER.md#11-how-this-work-was-made-the-author-and-the-ai-agents). This file keeps the order of events and the reasons;
the numbers are in [PAPER.md](PAPER.md). Scores in this file were often measured with older, more generous rules and are left out where they would mislead.

## 18 December: the wish, and a first model

An autopilot for stage light should follow live music. A signal-processing analyser (beat, energy) worked "sort of": it missed fast hi-hats, let singing dominate, and did not
recognise that a drop was coming. Research found good models for whole songs, none for live use and none for tension.

**First model (`base-v1`).** 0.9 M parameters, trained in 100 minutes on 730 songs of the Harmonix Set. Build-ups and drops were derived from
section names. Result: the energy curve was useful, tension stayed flat. *Lesson: section names do not contain tension.*

**First human reference.** The author marked 30 moments in his own recordings where he would change the light.

## 19 December: the change of plan

On a live evening the day before, the model had worked partly. Two ideas followed:

1. *Do not look for instruments, look for repetition and change.* "When I mix light, I react when an expected sound is missing or a new one appears."
2. *Generate the training music.* Only then is every change known exactly.

A generator was built in parallel by several agents: composer, renderer, sound library, realism test, transfer test. The first tracks sounded artificial ("like EDM everywhere");
real samples, real drum grooves and song forms taken from real songs followed. A separate analyser for real songs (stem separation, rules) found layers well but changes only at chance level against
the author's marks; it was used later only in parts.

## 20 December: first pattern model

504 tracks were ready. The transfer test showed that generated music alone is not enough and helps as pre-training. The first pattern model (`gen-a`) made the author say "tension works really well". `v3-mix-long`
followed: microphone simulation, automatic gain, tension devices for pop, hip-hop and band.

**Two reviewers** (two different AI models) independently criticised the evaluation: the decoder looked into the future, and several detections could count for one mark. Under strict rules, and with a tolerance of a beat instead of a bar, the hit rate fell from 47 % to 23 %. They
advised a blind human reference before any further training. The tool for it was built; the session never took place, and development went on against machine-made references. The search for public light shows with audio found none.
The TU Delft tracks with expert marks became the first independent check of tension.

## 21 to 22 December: v4, v4.1, v5

Goal: "a version as much better as possible by 11 pm". The repetition sensor and a separate network for the beat came in; 216 tracks with difficult situations were generated. The beat improved clearly, the changes a little. Training longer (`v5`)
helped the beat and changed tension away from what the author had liked, so `v4.1` combined both. *Lesson: more training on generated music no longer helps on real music.*

## 22 to 23 December: a language model as annotator, v6 and v7

Can a language model that accepts audio label songs? Smaller models could not hear and guessed; the large one passed a blind test on tracks with known answers. With hidden controls in every batch it annotated 587 songs.

* `v6`: four minutes of fine-tuning on the first 87 songs already improved real music. 25 minutes made it worse: too few songs.
* `v7`: joins and drop-outs computed from 377 songs with stems (302 for training). A small step. The network was hardly better on its own training songs than on new ones, so it was too small.

An error analysis of v4.1 had shown why real songs were needed: the model mostly heard loudness and missed 84 % of the entries that did not change the level.

## 23 to 24 December: v8

Five times the size, all sources at once, marks weighted by their measured reliability, a validation set that picks the checkpoint. Better than v7 in tension and in every type of change; section boundaries got slightly worse. The author: "does exactly what it should", except fills, a wandering "one", and the wish for a line
that follows the melody.

* **The one:** a bar tracker that assumes a steady tempo (no training).
* **Fills:** a labelling error was found. Left-out notes had been marked a median 0.65 s before anyone can hear them.

## 24 December: teacher and v9

RWC (free since February 2026) added real recordings with scores. The offline teacher `t1`, which hears the whole song, was clearly better than v8 and labelled 947 more songs. `v9` learned from it: better tension and fills, otherwise equal.
A rule against double events after a drop followed from a remark of the author.

## 24 to 25 December: the detour

A melody line, "the special sound of a song", and a reader for loops were tried in several forms. They worked on single songs and not in general. All of it was removed.

## 25 December: taking stock, v9.1

A review of the whole project found that the scores for switches, fills and releases were close to the limit of their reference (section 6.2 of the paper), that v8 and v9 differ clearly only in tension and fills, and that averaging them brings nothing. The
author decided to freeze the model.

The beat was compared with the newly published Beat This! Live: equal on Harmonix songs and dance music, clearly worse elsewhere. The cause was partly our own filter, which had thrown out every song with an unsteady passage. The new beat network (`v10-grid`)
learned from 834 instead of 358 such songs, with unsure moments masked. Better, but below the goal set beforehand (downbeat F 0.75 in the difficult group; reached 0.69). The author chose to keep the
own, smaller network. Result: **v9.1**.

While the tracker was ported to Python for this repository, a small error in the original was found (a comparison between scaled and unscaled values in rare frames) and corrected; no average changed by more than 0.001, single songs by up to 0.02.

## Names

| in the paper | runs in `data/gen/pattern/runs` |
|---|---|
| v3 | `v3-mix-long` (v1 and v2 are earlier sets of generated tracks, not models) |
| v4.1 | `v4-pattern` + `v5-grid` |
| v6 | `v6-liked` + `v5-grid` (`v6-pattern` was trained again later and differs) |
| v7 | `v7-pattern` + `v5-grid` |
| v8 | `v8-pattern` + `v8-grid` |
| v9 | `v9-pattern` + `v8-grid` |
| **v9.1** | `v9-pattern` + `v10-grid` |
| teacher | `t1` |

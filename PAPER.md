# Tension, Change and Beat: A Lightweight Causal Model for Music-Reactive Stage Lighting

Fabian Rafreider · December 2026 · technical report, not peer reviewed

## Abstract

Automatic stage light needs to know three things about music while it plays: is something building up, does something change now, and
where is the beat. Beat tracking is well studied. For the first two we found no public model that works live, and no labelled data with
audio. We describe a causal model with 2.9 million parameters that outputs a tension curve, moments of change and the beat with bar
position, 21.5 times per second. Its labels come from five sources: a music generator whose tracks are labelled by construction, songs
with separate stems, recordings with aligned scores, songs annotated by an audio language model, and an offline teacher that
hears the whole song. On 76 held-out real songs the correlation of the live tension curve with the machine-made reference rose from 0.15 to 0.39
over the versions; the offline teacher reaches 0.59. Expert marks in club music confirm that tension rises before drops, but show
smaller differences between the versions. We also measure what a perfect model could reach against such a reference:
for pattern switches about 0.44 in F-measure, close to our last two versions, while tension has much room left. Our beat network (0.9 million parameters) is
on par with Beat This! Live (2.1 million) on Harmonix songs and dance music, and clearly behind it on other genres (downbeat F 0.69
against 0.82). We report what did not work, and the open licence questions of the training data.

## 1. Introduction

A person who operates light follows the music in a specific way. They dim or hold back while tension rises, release it with the drop,
change the picture when the music changes, and keep movements on the beat. Software that wants to do this live has to hear these
things from the audio alone, without knowing the song and without seeing what comes next.

Three properties make the task different from most work in music information retrieval:

* **It is causal.** An answer that needs the following bar is useless on stage.
* **The interesting targets have no ground truth.** Whether a passage is tense, or whether a new hi-hat counts as a change, is partly a
  matter of interpretation.
* **It must run next to other software**, on a laptop and if possible in a browser.

Our contributions are:

1. a small causal network for tension, changes, song state and beat (section 4), with weights and code;
2. a way to obtain labels for these targets without human annotation, by combining five imperfect sources and weighting each by its
   measured reliability (section 3);
3. a **noise ceiling** for evaluations against machine-made annotations, which shows when a benchmark can no longer tell models apart
   (section 6.2);
4. an honest account of the development, including the versions that were not better, the ideas that failed (sections 7 and 8), and how a
   person and AI agents divided the work (section 11).

## 2. Related work

**Beat tracking.** Beat This [1] is an offline transformer without a dynamic Bayesian network behind it. Its live version, Beat This!
Live [2], is causal, predicts beats slightly ahead of time and improves clearly on BeatNet+ [3]. Bar-pointer models [4, 5] describe beat
and bar as a hidden position that moves on with a tempo; we run one forwards only.

**Structure and drops.** The Harmonix Set [6] provides beats and sections for 912 songs. Yadati et al. [7] studied drops in electronic
music; the data set of TU Delft with expert marks for drops, builds and breaks is our only human reference for tension.

**Synthetic training data.** Zehren et al. [8] trained drum transcription on generated music and found that human timing and diverse
patterns matter more than many sounds, and that pre-training on synthetic and fine-tuning on real music works best. Slakh [9] renders
existing MIDI files. We follow the same idea for a different target: labels about behaviour (repetition, change, build-up) that no MIDI
collection carries.

**Music for light.** Public recordings of light shows exist, but we found none that comes with the audio. We used one of them, MusiLux,
only to see how often designers change something: about 16 times per minute in the median show, 68 % of the changes on a beat. Our model
reports far fewer, larger moments. The dense movement in between has to come from the beat.

## 3. Data

![A held-out song: reference, teacher and live model](figures/example.png)

*Figure 1. A held-out rock song, chosen by rule: the median correlation among the held-out songs with a strong build. The live curve
finds the main build at 60 s but is flatter than the reference. Both networks also react at 32 s, where the reference marks a change but
no tension.*

### 3.1 Targets

| output | meaning |
|---|---|
| **tension** 0..1 | the music signals that something is about to happen: rolls, risers, opening filters, a crescendo with a goal, elements taken away before a drop. A loud steady groove is 0. |
| **switch** | the repeating pattern becomes another one and stays |
| **fill** | one bar departs from the pattern and returns |
| **enter**, **leave** | something joins, something drops out |
| **release** | tension resolves |
| **section**, **beat**, **downbeat** | structure and metre |

Three decisions shaped these targets. They name no instruments: the user of the model does not care whether a clap or a pad joined,
and "the behaviour of the music changed" can be learned from any style. All layers that change in the same bar are one event, with a
size: the audible share of the music that changed. And a causal model gets time: a drop-out can only be noticed when the expected
note is missing, so the soft training target stays up for as long as a detection is still useful (up to 2 s for *switch* and *leave*, 0.5 s for
*enter* and *release*).

### 3.2 Five sources of labels

| source | songs in training | gives | how reliable (measured) |
|---|---:|---|---|
| **Generated tracks** (3.3) | 765 | everything, exact in time | exact by construction, but not real music |
| **Audio language model** (3.4) | 467 | tension, all changes | tension r 0.83, switches 33 % right / 76 % found, on hidden controls |
| **Songs with stems** (3.5) | 292 | enter, leave | on generated tracks: enter 81 % right / 84 % found, large ones 97 % / 100 %. On real songs less certain (3.5) |
| **RWC, recordings with aligned scores** [10] | 139 | enter, leave, switch, fill | on generated tracks: 75 to 90 % right; finds only a third of switches and fills |
| **Songs labelled by our teacher** (4.3) | 947 | everything, soft | teacher against live model v8: tension r 0.60 / 0.39 on validation songs |

The beat network is trained apart: 730 Harmonix songs and 72 RWC pop songs with beats set by people, and 834 real songs with beats from
Beat This, used moment by moment only where its two decoders agree. Together the released model learned from **2 671 real songs and 765
generated tracks**. No non-derivative (ND) material is included. Every song is credited in [ATTRIBUTION.csv](ATTRIBUTION.csv), and
[DATA.md](DATA.md) describes how each source was obtained.

### 3.3 The generator

A rule-based composer writes complete arrangements in six styles (house, techno, drum and bass, hip-hop, pop, band) and a renderer turns
them into audio with 11 937 recorded single sounds from 29 freely licensed packs, synthesizers, effects and a mastering chain. Drum
grooves of the band style come from human performances (Groove MIDI [11]); the forms of pop, hip-hop and band tracks follow the section
order of Harmonix songs from the training split. The times of all labels come from the score and are exact to the sample. Only the size
of a change uses the measured loudness of the rendered layers.

*Tension in the generator* is a sum of devices. Each device (riser, roll, filter move, crescendo, stop, thinned-out bar and others) is a
span with a rising curve that ends at its release point; devices that overlap combine as `1 - prod(1 - a_i u_i)`, so more of them mean more
tension while the curve stays inside 0..1. Longer spans count more. The composer can also write decoys: a layer that only gets
louder, a filter that opens in the middle of a groove, a build that resolves into nothing.

*How close to real music is it?* Not very: a classifier told generated tracks from real ones with 85 % accuracy against FMA songs and 92 % against Harmonix songs (real against real:
49 to 55 %; the two real collections against each other: 83 %). Features of the patterns gave the tracks away more than features of the production.

*Does it help?* We trained the same small network for beat, downbeat and section changes with different material and tested it on 91 real
Harmonix songs:

| training | beat F | downbeat F | section F (±0.5 s) |
|---|---:|---:|---:|
| generated only | 0.81 | 0.55 | 0.27 |
| 10 % of the real songs | 0.85 | 0.55 | 0.19 |
| 10 % of the real songs + generated | 0.87 | 0.65 | 0.29 |
| all real songs | 0.89 | 0.74 | 0.38 |
| **generated first, then all real songs** | **0.91** | **0.77** | **0.39** |

Generated music alone is no substitute. As pre-training it gave a small gain even with all real songs (downbeat +0.036, 95 % interval
+0.019 to +0.054) and a larger one when real songs are few. The pre-trained runs had 10 000 steps on generated music before the same 10 000 steps on real music,
so part of the gain may come from longer training. Mixing it into every batch hurt when all real songs were available. This is why
later versions start mostly on generated and end mostly on real music.

### 3.4 Annotation by an audio language model

587 songs from the Free Music Archive (FMA) [12] were annotated by GPT-6.3 Astra (OpenAI), which accepts audio. It received each song as
anonymous 18 s excerpts with a spectrogram for orientation and wrote break points for tension, a list of events with type, size and
time, and the time spans in which each instrument plays.

Whether such a model really listens cannot be taken for granted. We therefore

* ran a blind test first on 12 generated tracks: a smaller model of the same family, which could not hear the audio and derived labels from signal
  statistics instead, scored at chance in both of its runs (tension r 0.07 and −0.03);
* hid 28 generated tracks with known answers among the songs, and gave 14 songs twice.

| on the 28 hidden controls (±2 s) | marks that are right | true events found |
|---|---:|---:|
| switch | 33 % | 76 % |
| fill | 68 % | 29 % |
| enter | 59 % | 65 % |
| leave | 61 % | 58 % |
| release | 77 % | 30 % |
| tension, correlation | 0.83 | |

The annotator marks 2.3 times more switches than there are. It is consistent about it: on songs it heard twice, its switches agree with F 0.77 (enter and leave 0.65, fills 0.59). The error
is a bias, so more annotations do not remove it. Marks with a large size are far more often right than small ones (switches: 5 % at size 0.3,
68 % at size 0.75), so **every mark is weighted in training by how often marks of its type and size were right on the controls**, and
"nothing marked here" counts less for event types the annotator tends to miss.

### 3.5 Songs with stems

For 377 songs whose instruments are available as separate files under Creative Commons licences, joins and drop-outs are computed: a stem
sounds, is heard in the mix, and keeps playing. The rules were checked on 12 generated tracks (table in 3.2), which were run again after every change of the rules. On real
music the picture is mixed. "Who plays now" agreed with human annotations of 50 jazz recordings 97 % of the time. Against the activation curves of MedleyDB (46 songs) our rules found 71 to 95 % of
the joins, but only 42 to 84 % of our joins and 22 to 76 % of our drop-outs were in those curves too, partly because the curves are smoothed over short pauses. Pattern switches and fills could not be computed reliably (48 to 52 % right) and
are masked out.

## 4. Model

### 4.1 Input

Mono audio at 22.05 kHz becomes 80 mel bands of the power spectrum (window 93 ms, hop 46 ms), the format in which the Harmonix Set is
published. A causal automatic gain follows the loud parts (3 s up, 20 s down): a phone recording and a mastered track arrive at the same level,
while a breakdown stays quieter than a drop.

### 4.2 Two networks

| | parameters | outputs |
|---|---:|---|
| `pattern` | 2.01 M | tension, changes with size, song state, energy |
| `grid` | 0.88 M | beat, downbeat, section |

Both are temporal convolutional networks with two speeds. A small 2D front end over frequency and time feeds a fast branch at the frame rate
(residual blocks with dilations 1 to 64). Averages over 8 frames feed a slow branch (dilations 1 to 32). Together they see 59.5 s of the past.
There is no recurrence and no attention, only operations that every inference engine offers.

`pattern` also has a **repetition sensor** without trainable parameters. A change of pattern means "this bar no longer repeats the last ones", and
a convolutional network has to discover that comparison at an unknown lag. The sensor computes it: the similarity of the newest 0.4 s and 1.9 s
to the music at every lag from 0.2 to 8 s, once by spectral shape and once by movement in time. A single number from this comparison, without
any training, separated bars with a pattern switch from ordinary bars with an AUC of 0.80 on generated tracks.

Two networks instead of one because the tasks seemed to disturb each other: with a shared network the downbeat F on Harmonix was 0.67, with a separate one, trained further on real
music only, 0.77.

### 4.3 The offline teacher

The teacher t1 (2.58 M parameters) runs one such network forwards and one backwards over the song, so that every moment also knows about a minute of what
follows. It is trained on the same labelled songs. It was allowed to label new songs only because it passed a test fixed beforehand:
clearly better tension and no worse switches and releases than the live model v8 on validation songs. It then labelled 947 more songs from
the FMA. The live model learns its probabilities, not yes or no.

### 4.4 From curves to events and bars

*Events* are peaks of a curve, delivered as a live system can: a peak is confirmed one frame (46 ms) later, and the next event of that type needs
the curve to fall below 60 % of its height first. Without that rule, 31 % of the switches of v9 were a second event on the same hump, typically
after a drop.

*Bars* come from a bar-pointer model over the beat and downbeat curves. It assumes that music keeps its tempo and metre, so a peak where a beat is
due counts a lot and one in between hardly at all. On 91 Harmonix songs this raised the downbeat F of v8 from 0.77 to 0.84 and cut jumps in the count from 4.4 to 1.1 per
minute, without training.

## 5. Training

* **Batches** of 16 chunks of 48 to 95 s. `pattern`: in the first quarter of the training (teacher: 35 %) 12 of 16 chunks are generated, afterwards 11 of 16 are real. `grid`: real music only, 9 of 16 chunks with
  beats set by people, the others with beats from Beat This.
* **Losses.** Events: binary cross-entropy on soft targets, weighted by size and trust. Tension: smooth L1 in which frames with tension count four times and values that are
  too low cost 2.5 times more than values that are too high; without this, v8 stayed close to zero whenever it was unsure. Labels a source does not have are
  masked. On stem and RWC songs, an earlier version of the network supplies the missing tension targets so that they do not drift.
* **Augmentation** simulates a microphone in a room: equalisation, small speakers, reverb, noise, compression, level, short dropouts, ±8 % tempo. In addition, random frequency bands are
  masked and shifted, because real songs are few and timbre should not identify them.
* **Optimisation.** AdamW, learning rate 1.5e-3 with cosine decay, moving average of the weights. The checkpoint is chosen on validation songs that are not trained on.
* **Hardware.** One laptop (Apple M3, 10 GPU cores, 16 GB of memory). The released parts took 171 minutes (`pattern`), 226 minutes (teacher) and 90 minutes (`grid`).

Every configuration was trained once. Differences of 0.01 to 0.02 between versions can be chance.

## 6. Evaluation

### 6.1 Protocol

* **76 real songs** (289 minutes, nine kinds of music) annotated by the language model and never used to train `pattern`.
* The decoder is the one a live system can run. Detections and references are matched one to one within ±1 s.
* The threshold of each detector is chosen on one half of the songs and applied to the other. Differences between versions are given as 95 % intervals of a paired bootstrap over songs.
* **Human references** exist for three things: club music with expert marks (TU Delft, 339 tracks, never trained on), beats of Harmonix and RWC, and the opinion of the author while listening.

Early in the project we counted more generously: with a decoder that looked ahead, several detections allowed for one reference, and a tolerance of a bar. With a live decoder, one-to-one matching and a tolerance of one beat, the hit
rate on our first real reference (30 light changes marked by the author) fell from 47 % to 23 %. We mention this because such choices are easy to miss in reports.

### 6.2 Estimating the Limits of Machine-Generated References

The reference is itself imperfect. To see how much that limits a score, we take the exact truth of the 28 hidden control tracks, pretend it is the
output of a model, and score it against the annotator's marks:

| measure | perfect model |
|---|---:|
| switch, F | 0.44 |
| switch, only marks that are probably right | 0.59 |
| any change, F | 0.61 |
| enter / leave / release / fill, F | 0.58 / 0.56 / 0.40 / 0.31 |
| tension, correlation | 0.83 |

This is an orientation, not a hard limit. It comes from generated tracks and may differ on real music. It depends on how small a true change may be to count (without changes below size 0.18: switch 0.39, release 0.54, fill 0.41). And a
model that learns the habits of the annotator can exceed it, as the teacher does for switches and releases. But it shows which comparisons still mean something: for switches, fills and releases our last versions are close to it; for
tension, enter, leave and "any change" there is room.

## 7. Results

### 7.1 Versions

| version | date | what changed |
|---|---|---|
| v3 | 20 Dec | generated tracks and Harmonix; microphone augmentation, automatic gain |
| v4.1 | 21–22 Dec | own network for the beat, repetition sensor, tracks with difficult cases |
| v6 | 23 Dec | first 87 songs annotated by the language model |
| v7 | 23 Dec | + 302 songs with stems |
| v8 | 24 Dec | network five times larger, 467 annotated songs, trust weights, beat labels from Beat This |
| v9 | 24 Dec | + teacher with 947 more songs, RWC, corrected fill times, tension loss against flat curves |
| **v9.1** | 25 Dec | v9 with a new beat network trained on more varied music; everything else identical |

[HISTORY.md](HISTORY.md) tells the development in order, with the reasons.

### 7.2 Tension and changes

![Versions against the ceiling](figures/versions.png)

*Figure 2. All versions on the same 76 songs. Dashed: what a perfect model would score against this reference (6.2).*

| | tension r | strong builds noticed | switch F | fill F | enter F | leave F | release F | any change F |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v3 | 0.15 | 34 % | 0.25 | 0.14 | 0.29 | 0.20 | 0.25 | 0.38 |
| v4.1 | 0.17 | 28 % | 0.27 | 0.14 | 0.31 | 0.20 | 0.28 | 0.41 |
| v6 | 0.27 | 34 % | 0.33 | 0.18 | 0.30 | 0.24 | 0.32 | 0.44 |
| v7 | 0.27 | 35 % | 0.35 | 0.15 | 0.32 | 0.24 | 0.32 | 0.45 |
| v8 | 0.34 | 41 % | **0.42** | 0.19 | 0.36 | 0.29 | 0.37 | 0.48 |
| **v9 / v9.1** | **0.39** | **57 %** | 0.39 | **0.26** | 0.36 | 0.30 | 0.37 | 0.49 |
| teacher t1 (not live) | 0.59 | 85 % | 0.47 | 0.26 | 0.38 | 0.37 | 0.47 | 0.51 |

*Strong builds: 100 passages in which the reference exceeds 0.4; noticed when the curve passes 0.3 somewhere inside. Any change: all types merged; only reference marks that are probably right count, and the model's fills are left out.*

* **From v8 to v9, tension (+0.01 to +0.09) and fills (+0.01 to +0.12) improved beyond chance** on these songs. The lower switch score of v9 is not reliable: on the 44 validation songs v9 was
  ahead. On all 120 songs that were not used for gradient steps (76 held-out and 44 validation songs, which did choose checkpoints and thresholds), switches are equal (0.39 to 0.40), and v9 is also slightly better at leave and any change. Averaging the two networks gave no measurable gain.
* **The largest step for changes came with v8**, which changed several things at once: five times more parameters, five times more annotated songs, trust weights, a new way to choose the checkpoint. We cannot say which mattered most. Stems
  alone (v7) did little; v7 found joins in its own training songs hardly better than in new ones, a sign of too little capacity rather than too little data.
* **Part of the higher tension of v9 is a raised floor.** The curve is higher everywhere, also where nothing builds.
* **The gap between live model and teacher is large for tension.** How much of it is knowledge of the future, and how much the live network could still learn, is open.

![Tension per kind of music](figures/tension_by_genre.png)

*Figure 3. Tension works best where builds are explicit. Slow suspense, in which nothing gets louder or faster, is the weakest case: the
network sees one minute, the repetition sensor eight seconds.*

### 7.3 Against people

**Expert marks in club music** (TU Delft, 112 tracks of the test half whose marks fit the audio; nothing was tuned on them):

Value (in brackets: the same marks shifted in time, i.e. chance):

| | v3 | v8 | v9.1 | teacher |
|---|---:|---:|---:|---:|
| tension inside against outside a build, AUC | 0.67 (0.49) | 0.70 (0.48) | 0.70 (0.48) | 0.77 (0.47) |
| drops with raised tension before them | 81 % (33 %) | 97 % (43 %) | 97 % (47 %) | 99 % (50 %) |
| rise of tension inside a build | 0.14 (0.00) | 0.18 (0.00) | 0.21 (0.00) | 0.30 (0.00) |
| release reported at a drop (±3 s) | 76 % (28 %) | 91 % (28 %) | 92 % (29 %) | 93 % (20 %) |

The model clearly hears builds and drops. As a ranking of versions this test is sobering: the distance to chance before drops is about 50 points for all of them, and v9 separates builds from the rest no better than
v8. Only 38 % of the phases in which v9 shows clear tension lie inside a build marked by an expert (v3: 42 %; development half), and only about 8 % of the reported releases are drops. Some of the others will be smaller resolutions that the experts did not mark, some are false alarms;
the marks cannot tell.

**The author's opinion**, while watching the curves with his own music, was positive for almost every version from the first pattern model on ("tension is really perfect on almost everything"
for v3, with one song that "does not work at all"; "does exactly what it should" for v8), although the scores of these versions differ by a factor of two. This was not a blind test. It says that
the output is useful, and also that such impressions cannot rank versions.

### 7.4 Beat and bar

78 real songs with beats set by people. None of the beat networks was trained on them (for Beat This, according to its published data split; our `pattern` network saw 52 of the RWC pieces, but outputs no beats). The weakness of v9 on the last group was the reason
to train v9.1, so for that group the test is no longer untouched.

Beat F / downbeat F:

| | v9 | **v9.1** | Beat This! Live (2.1 M) | Beat This! Live Large (20 M) | Beat This, whole song (20 M) |
|---|---:|---:|---:|---:|---:|
| Harmonix, mostly pop (20 songs) | 0.96 / 0.93 | **0.96 / 0.93** | 0.96 / 0.90 | 0.95 / 0.91 | 0.94 / 0.87 |
| RWC dance (15) | 0.96 / 0.86 | **0.95 / 0.86** | 0.95 / 0.85 | 0.97 / 0.85 | 0.97 / 0.87 |
| RWC rock, pop, latin, jazz, world (43) | 0.81 / 0.61 | **0.85 / 0.69** | 0.88 / 0.82 | 0.90 / 0.83 | 0.90 / 0.83 |
| – rock (6) | 0.76 / 0.62 | 0.87 / 0.76 | 0.86 / 0.84 | 0.90 / 0.86 | 0.91 / 0.88 |
| – pop (6) | 0.90 / 0.79 | 0.95 / 0.84 | 0.98 / 0.93 | 0.98 / 0.95 | 0.98 / 0.95 |
| – latin (9) | 0.90 / 0.49 | 0.91 / 0.57 | 0.91 / 0.75 | 0.95 / 0.76 | 0.93 / 0.78 |
| – jazz (9) | 0.80 / 0.57 | 0.84 / 0.66 | 0.81 / 0.89 | 0.83 / 0.89 | 0.80 / 0.89 |
| – world (13) | 0.74 / 0.63 | 0.78 / 0.68 | 0.87 / 0.76 | 0.87 / 0.76 | 0.89 / 0.75 |

The downbeat difference between Beat This! Live and v9.1 is chance in the first two rows (95 % intervals −0.09 to +0.01 and −0.10 to +0.06) and clear in the third (+0.08 to +0.19).

![Beat and downbeat against Beat This](figures/beat.png)

*Figure 4. Same songs, same metric (±70 ms).*

* On Harmonix songs and dance music our beat network equals Beat This! Live with less than half of its parameters. The Harmonix row may favour us: only mel spectrograms are published there, so the other
  models received a converted input.
* On everything else it is behind, also on the six pop pieces of RWC (downbeat −0.09). Our training music explains part of it. For v9 a song was used only when its whole tempo was steady, which had removed half
  of the bands. v9.1 keeps every song and masks the unsure moments, adds songs with stems and 72 RWC pop songs with beats set by people, and was trained longer. Together this raised the downbeat F in the last group from 0.61 to 0.69 at the same size; we did not separate the
  causes.
* The bar tracker helps steady music in particular. Beat This! Live was tested with its own peak picking, without such a stage. To run it on a CPU we replaced its
  attention routine by an equivalent one with the same causal window.

### 7.5 Size and speed

| networks only | parameters | size | computing per second of music* |
|---|---:|---:|---:|
| **v9.1** | 2.9 M | 11.6 MB | 0.8 ms |
| its beat network alone | 0.9 M | 3.5 MB | 0.3 ms |
| Beat This! Live | 2.1 M | 8.4 MB | 17 ms |
| Beat This! Live Large | 20 M | 81 MB | 25 ms |

\* One core of an Apple M3, a whole song at once.

The whole Python package needs about 23 ms per second of music on one core (features 16, networks 1, events and bars 6), or 2.3 % of the core. Live use costs more, because our reference implementation runs the
networks again over the last 74 s for every update: about 40 ms on four cores, 70 ms on one. A version that keeps its state between updates would be close to the numbers of the table.

## 8. What did not work

* **A melody line.** The wish was light that follows the notes people hum. A public note detector heard 95 % of the melody notes in real songs, but choosing them among all
  others failed (best F 0.38 on real songs with known melody). Twice the network and four times the training changed nothing.
* **Special tones.** Finding the one sound that makes a song recognisable worked on the song it was developed with and was unreliable on others: 41 % of the announced notes were really played in recordings, 62 % in generated tracks. Tuned strictly it was
  almost always silent. We dropped it: the system does not know what is special to a listener.
* **Longer training.** 25 minutes instead of 4 on 87 annotated songs made the result worse (v6). The mean validation score of v9 hardly moved in the last two thirds of its training; only tension still rose a little.
* **Real grid labels only** in a shared network: +0.03 downbeat F on real music, at the cost of generated music. Below the gain of 0.05 we had fixed beforehand, so it was dropped.
* **Fills from drum stems:** 30 to 50 % right, not used.
* **A silent labelling error.** In the generated tracks, 95 % of the fills in which something is *left out* were marked at the bar line, a median 0.65 s before anything could be heard. We noticed only
  because the language model's marks came consistently later. v9 was the first version trained on corrected times, and the first whose fills improved clearly (0.19 to 0.26); it changed in other ways, too.

## 9. Limitations

* **The main reference is a language model.** It annotated the training songs and the test songs. Scores measure agreement with it, and it shares its biases with the model. The Delft marks, the
  RWC scores and the human beats are the independent checks.
* **The tension curve is flat.** In the last two seconds before a strong release it averages 0.23 where the reference has 0.45. When it does indicate a build, the reference agrees only in 29 % of the time (teacher: 51 %).
* **Labels of joins and drop-outs** from stems were verified mostly on generated tracks; on real songs they agree only partly with other annotations (3.5).
* **Types are often confused.** 31 to 46 % of the reported events of a type lie on a mark of another type. We recommend to use "something changes" with its size, and the type as a hint.
* **Genres.** Quiet pop, slow suspense, latin and jazz are weak. Classical and non-Western music were not tested.
* **Microphones.** Training simulates a room. The effect was not measured on real room recordings with a reference.
* **One run per configuration**, and the 76 test songs were looked at after several versions. The released numbers may be slightly optimistic.

## 10. Data licences

About two thirds of the real songs with a Creative Commons licence require ShareAlike and non-commercial use, so we intend to release the weights for non-commercial
use only. Two questions are open: the licence text of the Harmonix spectrograms, and the terms for training on the output of a commercial language model. [DATA_LICENSES.md](DATA_LICENSES.md) lists every source, what we
checked and what we did not. No audio is distributed.

## 11. How this work was made: the author and the AI agents

This project was carried out with AI agents, which wrote all code and most of the text, ran the experiments and drafted this report. The author is a lighting designer, not an audio engineer. Because "made with AI" can mean
anything from a spell check to a single prompt, this section says who contributed what. It is based on the complete chat log; [AI_COLLABORATION.md](AI_COLLABORATION.md) gives dates, quotes and example prompts. An agent that had not written
this section checked it against the log, in both directions; several ideas were then moved from "author" to "exchange", and some from "agents" to "author".

### 11.1 Who had which idea

**Most of the guiding ideas came from the author**, usually from the practice of operating light: what to listen for, which direction to take, and when something was wrong. **The methods came from the agents**: how to turn an idea into labels, networks and tests. Some ideas
arose between the two, and a few reached the project through the author from conversations with another AI assistant.

**Ideas of the author**

| idea | what the agents made of it |
|---|---|
| Train an own model for *live* use, with the good existing models as a basis | causal network, choice of teachers and data |
| How light follows a build-up: take the energy down before the drop, so that it can come up again | the reason why the model needs more than loudness |
| **A change is noticed when an expected sound is missing or a new one appears**; compute repetition from the separate stems of songs | change types, "established pattern" rule, search for legal sources, rules for joins and drop-outs |
| **Name no instruments, only changes of behaviour** | events merged over all layers, with a size |
| **Generate training music**, close to real genres in its patterns, and measure how close it is | composer, renderer, exact labels, realism test |
| Take the form of generated songs from real songs | song skeletons from the Harmonix training split |
| Let the author judge the result by listening, on real music | viewer with live mode |
| **Let a language model that can hear annotate songs**, and send it to songs that contain what the model does badly | blind test, hidden controls, weights by measured reliability |
| Long withholding is tension, too ("Let It Happen") | a separate curve; only partly solved |
| The beat is steady, so expect it where it would come next | bar-pointer tracker |
| **First an own large model that knows the whole song, then let it label many songs for the small live model** | two-directional teacher, admission test, soft labels |

**Ideas that arose in the exchange**

| idea | how |
|---|---|
| **Tension** as an output | The author described the light logic. An agent proposed a tension value. The author's marks then showed that loudness and energy do not explain where to dim, "because you can already hear that a drop is coming". Later the author asked for it as a training target of the new model. |
| Repetition and novelty instead of energy | Both terms came from a list by another AI assistant. The author recognised their own way of mixing light in them and made them the new direction of the project. |
| Teacher and student | Described by an agent on the first day as the usual way to a live model; extended by the author to an own teacher (above). |
| Synthetic music first, then real | Known from the literature [8], proposed by an agent, confirmed by our transfer test, made the general strategy by the author. |
| Train for what has no labels | An agent offered it as the second of two options and recommended the other. The author chose this one, and it became the core of the model. |
| Decoys: a rise that leads to nothing | On a list of difficult cases by another assistant, brought in by the author, built by agents. |

**Ideas of the agents:** the network with two speeds and the repetition sensor, separate networks for beat and behaviour, the simulated microphone, tension as a sum of devices, soft targets that allow a delay, hidden controls and trust weights, the live decoder, masking unsure moments of the beat teacher, the
noise ceiling, and limits fixed before a test. Agents also found the RWC and TU Delft data.

None of the building blocks is new in itself; section 2 names the sources we know.

**The main decisions** were the author's: the change from energy to patterns, the generator, no instruments, which version felt right, dropping the melody and special-sound line, freezing the model, and keeping the smaller beat network of our own although a public one is better on some genres. Within
these limits the agents decided a lot on their own, for example the architecture of v4 in one evening with nothing but a goal and a deadline.

### 11.2 Setup

* **One lead agent in one long conversation** with the author (18 to 25 December, about 285 runs, the first ones about the light software itself), in the coding environment Claude Code inside the desktop app T3 Code, with access to the files, the shell and the web of one laptop. It ran on Claude Fable 5.2 and Claude Opus 5.5 / 5.6 (Anthropic), for three runs on GPT-6.3 Astra (OpenAI).
* **130 delegated tasks** to other agents: 69 to Claude Opus, 23 to Claude Fable, 31 to GPT-6.3 Astra, 7 to smaller models. 96 were completed, 22 failed (usage limits, network), 12 were cancelled. They usually worked in a folder of their own and knew only their brief, not the conversation.
* **Memory outside the conversation.** Agents forget and break off. Every work stream therefore kept a status file with results, open points and the exact commands to resume; long jobs could be continued, and rules that applied to all agents stood in one common brief.
* **A second conversation** (25 to 26 December), which knew the first only from its log, took stock of the project, trained the beat network of v9.1 and built this repository.

### 11.3 Prompting

**Author to lead agent.** No prompt templates and no technical specifications: about 200 short messages in German, often dictated, with a median length of 18 words. They describe what was heard, what a person at the desk would do, and what to try next. For example: *"After a drop there are
almost always two pattern switches."* From this the agent worked out that 31 % of the switches were second events on the same hump, and changed the decoder.

**Lead agent to other agents.** The opposite: written briefs in English with a median of about 600 words. They had recurring parts: the goal *and the reason for it*; which files to read first; what is already known or ruled out; the exact scope and what must not be touched; how success is measured; limits (memory, licences, no publishing);
and the request to report honestly what could not be verified.

**Patterns that helped.** (a) *Independent answers first, discussion afterwards:* two reviewers from different companies each wrote a review without seeing the other, then exchanged up to three rounds until they agreed. (b) *Asking for an attack:* one agent was told to find the most likely way a plan fails.
(c) *Not telling the expected answer* to an agent that checks something. (d) *Letting an agent say no:* the language model had to stop when it could not hear, instead of guessing.

### 11.4 How ideas were tested

1. **Research and proposal.** The agent answered with options, costs and a recommendation. The author chose.
2. **The cheapest test that could prove the idea wrong,** before any training where possible. The value of the repetition sensor was first measured as a single untrained number; the language model first had to annotate 12 tracks with known answers.
3. **A limit fixed beforehand** for larger steps. The teacher had to beat the live model clearly before it was allowed to label songs. A change to the beat training needed +0.05 and was dropped at +0.03. v9.1 missed its limit (0.75, reached 0.69); it was kept because it is better than its predecessor, and this report says so.
4. **Measurement on songs the model had not seen,** always next to the previous version and to chance.
5. **Listening.** The author played music of their choice through the viewer or live and described what was wrong. This found or made clear what the scores did not: double events, missing slow suspense, fills that never came (which led an agent to the error in their labels), builds that should climb steadily. Single impressions can mislead: one tension curve looked
   better than another although both came from the same network. The author suspected the different starting point, and a measurement confirmed it.

### 11.5 A typical iteration

A round took between ten minutes and a night: *listening → description → proposal → decision → implementation by one or more agents → training → comparison → listening.* Two examples:

* **v6 to v8, 22 to 24 December.** In the evening the author asked whether a language model could annotate the songs. A blind test followed at once, and about an hour later more than 100 songs were annotated. Four minutes of training on 87 of them showed a gain; 25 minutes gave less (too few songs). The next day the total rose to 587 songs, in an order chosen by an error
  analysis; stems came in as a second source, and overnight a network five times larger was trained.
* **The melody, 24 to 25 December.** The author wished for light that follows a recurring tune. Six attempts in about 30 hours each fixed the last complaint, mostly on the same song. The agent proposed a limit at which to stop; the author preferred to continue. In the end it worked on that song and unreliably on others, and was removed.

The second example shows the main weakness of this way of working. Trying things is so cheap that one can go on for a long time without a reference that says whether it gets better. The two reviewers had advised on 20 December to record a blind reference by the author first. The tool was built, the session never took place. The expert marks of TU Delft filled the gap only for club music.

### 11.6 Reliability of the agents' work

Agents made errors that looked like results: labels more than half a second too early, thresholds chosen on the songs that were then reported, a claim that v8 was better at switches, which vanished on more songs. What helped were parity tests between implementations (590 automatic tests in the training code), hidden controls, and checks by agents that did not know the
expected answer. One such agent compared this report with the raw data and found 44 points to correct, several of them flattering to us. The tables listed under "Reproducibility" can be recomputed with the published scripts; other numbers in the text come from the working notes. The author has not verified the code line by line, and readers should treat
the results accordingly.

## 12. Conclusion

A useful live model for tension and change can be trained on a laptop, about eight hours for the released parts, without a single human annotation of these targets. For pattern switches, fills and releases, our reference can hardly tell better
models apart any more, so better labels are worth more there than another version. For tension there is a clear gap to a model that hears the whole song, and we do not know yet how much of it a live model can close. The most
direct next steps are to let the live model predict the coming release, to give it a memory of several minutes for slow suspense, and to collect a reference from people who operate light.

## Reproducibility

| | |
|---|---|
| tables 7.2, 6.2, figures 2 and 3 | `src/training/bench/versions.py` → `results/versions.json` |
| table 7.3 | `src/training/gen/pattern/delft.py` → `results/delft.json` |
| table 7.4, figure 4 | `src/training/bench/beat.py` → `results/beat.json` |
| table 3.3 | `src/training/gen/probe/` → `results/transfer.md` |
| table 3.4 | `src/training/gen/pattern/astra_score.py` → `results/annotator.txt` |
| table 7.5 | `src/training/bench/speed.py` → `results/speed.json` |
| figures | `src/training/bench/figures.py` |

## References

1. F. Foscarin, J. Schlüter, G. Widmer: *Beat This! Accurate Beat Tracking Without DBN Postprocessing.* ISMIR 2024. arXiv:2407.21658
2. B. Juhász, G. Widmer, J. Schlüter: *Beat This! Live – Online Beat and Downbeat Tracking by Predicting the Future.* ISMIR 2026. arXiv:2611.34277
3. M. Heydari, Z. Duan: *BeatNet+: Real-Time Rhythm Analysis for Diverse Music Audio.* TISMIR 7(1), 2024
4. N. Whiteley, A. T. Cemgil, S. Godsill: *Bayesian Modelling of Temporal Structure in Musical Audio.* ISMIR 2006
5. F. Krebs, S. Böck, G. Widmer: *An Efficient State-Space Model for Joint Tempo and Meter Tracking.* ISMIR 2015
6. O. Nieto, M. McCallum, M. E. P. Davies, A. Robertson, A. Stark, E. Egozy: *The Harmonix Set: Beats, Downbeats, and Functional Segment Annotations of Western Popular Music.* ISMIR 2019
7. K. Yadati, M. Larson, C. C. S. Liem, A. Hanjalic: *Detecting Drops in Electronic Dance Music: Content Based Approaches to a Socially Significant Music Event.* ISMIR 2014
8. M. Zehren, M. Alunno, P. Bientinesi: *Analyzing and Reducing the Synthetic-to-Real Transfer Gap in Music Information Retrieval: the Task of Automatic Drum Transcription.* arXiv:2407.19823
9. E. Manilow, G. Wichern, P. Seetharaman, J. Le Roux: *Cutting Music Source Separation Some Slakh: A Dataset to Study the Impact of Training Data Quality and Quantity.* WASPAA 2019. arXiv:1909.08494
10. M. Goto, H. Hashiguchi, T. Nishimura, R. Oka: *RWC Music Database: Popular, Classical, and Jazz Music Databases.* ISMIR 2002; *Music Genre Database and Musical Instrument Sound Database.* ISMIR 2003
11. J. Gillick, A. Roberts, J. Engel, D. Eck, D. Bamman: *Learning to Groove with Inverse Sequence Transformations.* ICML 2019. arXiv:1905.06118
12. M. Defferrard, K. Benzi, P. Vandergheynst, X. Bresson: *FMA: A Dataset for Music Analysis.* ISMIR 2017. arXiv:1612.01840

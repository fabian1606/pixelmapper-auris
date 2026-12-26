# Author and AI agents: who did what

Supplement to [section 11 of the paper](PAPER.md#11-how-this-work-was-made-the-author-and-the-ai-agents). Source: the complete log of the conversation between the author and the lead agent (18 to 25 December 2026). Quotes are translated from German and shortened;
times are UTC. An idea is credited to whoever brought it into the conversation first. That does not mean it was new to the world.

## Ideas of the author

| when | in the author's words | led to |
|---|---|---|
| 18 Dec 14:17 | "There is a build-up, then the energy has to go down again so that it can come up. That is how you do light. ... It should be able to recognise that a drop is coming." | the need for something other than energy |
| 18 Dec 14:22 | "Can we train a live model that can do this? We take the good models, take audio tracks as a basis ... and train a model specifically for that." | the project |
| 18 Dec 17:17 | "I would like to tap where I would like to have which effect, and then look for patterns." | 30 light marks, the first human reference |
| 19 Dec 12:46 | "The separate tracks a song is built from ... to recognise repetition better, for example a bass line that repeats and then stops. ... another approach than energy, but that is how I mix light." | stems as a source |
| 19 Dec 12:52 | "You notice something new at the moment when an expected sound is missing or a new one appears." | definition of the changes |
| 19 Dec 13:03 | "First train a large model and then distil it." | own teacher and student |
| 19 Dec 16:26 | "I am not sure whether we could even generate synthetic data as a basis." | the generator |
| 19 Dec 16:34 | "Do not look for drums explicitly, only for the same sounds. ... Look for patterns everywhere." | instrument-free analysis |
| 19 Dec 16:47 | "Different chords in the same strumming: it is not the key that is the same, but the pattern of how they are played." | rhythm and pitch labelled separately |
| 19 Dec 16:54 | "Build this generator so that it is as close as possible to real music, not in sound but in the patterns. Think of something to measure that." | realism test, transfer test |
| 19 Dec 20:20 | "Would it make sense to take existing songs and derive the parameters from them?" | song forms from real songs |
| 20 Dec 16:07 | "Changes of behaviour are almost better than instruments, because then we are not tied to an instrument." | the final targets |
| 20 Dec 16:09 | "Things that build tension: something gets louder and louder, or faster and faster. ... Train this level of tension as well." | tension in the pattern model |
| 20 Dec 21:07 | "Start a Fable and an Astra agent, they should discuss how they would improve the setup. The goal is the smallest change for the best result." | the external review |
| 20 Dec 23:15 | "I do not want to sit there for two hours and set markers. ... My idea was to make a game out of it." | not built |
| 22 Dec 22:41 | "Can you let ChatGPT analyse the tracks?" | the language model as annotator |
| 23 Dec 00:49 | "A very long intro ... you notice how slowly tension builds, because no singing starts and it is always the same." | slow suspense as a separate curve |
| 23 Dec 00:53 | "Look at what is still wrong, ... and let Astra annotate songs that contain exactly these things." | annotation aimed at weaknesses |
| 23 Dec 17:22 | "The point where I started is not exactly the same. Does that make a difference?" | test of how much tension depends on the start |
| 24 Dec 06:21 | "I would assume that the beat stays the same, and boost the probability where it would come next." | bar tracker |
| 24 Dec 06:26 | "Train two models. One that knows the whole song ... with it we can produce lots of training data, and then a smaller one that has to work live." | teacher t1 and v9 |
| 24 Dec 23:01 | "After a drop there are almost always two pattern switches." | one hump, one event |

## Ideas that arose in the exchange

| idea | how it came about |
|---|---|
| Tension as an output | 18 Dec 14:17 the author describes the light logic of a build-up; 14:18 an agent proposes a tension value from typical signs; 17:46 the agent notes that the author's dim marks do not follow energy; 17:48 the author: "I would slowly dim there, because you can already hear that a drop is coming." |
| Repetition and novelty | 19 Dec 12:37 the author shares a conversation with another AI assistant that lists both terms and calls novelty valuable; 12:46 the author makes them the direction and proposes stems as the way to get them |
| Teacher and student | 18 Dec 14:23 an agent describes it as the usual way; the author asks for an own large model on 19 Dec and an own whole-song teacher on 24 Dec |
| Labels for build-ups and drops from existing annotations | 18 Dec 14:23 and 14:30 agent, 14:44 author |
| Real music in every training; synthetic first, then real | 19 Dec 16:27 agent, from the literature; 16:54 author: "I would already include real music in the training"; 20 Dec confirmed by the transfer test; 24 Dec the author's strategy for v9 |
| Tasks without real labels | 20 Dec 12:50 an agent offers it as the second of two ways and recommends the first; 16:04 the author: "That is the exciting part. ... And then I look at the result." |
| Decoys, builds with an unexpected end | on a list by another AI assistant, brought in by the author on 20 Dec; built by agents |
| Error in the fill labels | 24 Dec 06:21 the author reports that fills are almost never recognised; 07:19 an agent finds that they were labelled too early |
| Comparison with Beat This | asked for by the author; extended by an agent to the live version and to songs nobody trained on |
| Active learning, a generator that learns from the model's errors | from another AI assistant, brought in by the author; built as a review mode (hardly used) and as scenarios |

## Ideas of the agents

| | |
|---|---|
| model | causal network with two speeds, repetition sensor, separate networks for behaviour and beat, size of a change as an output |
| targets | tension as a combination of devices, soft targets with an allowed delay |
| data | design of composer and renderer; match of the input to the Harmonix format; rules for joins and drop-outs; RWC and TU Delft as sources; more varied songs for the beat, with unsure moments masked |
| annotation | anonymous excerpts, hidden controls, repeated songs, weights by measured reliability |
| evaluation | live decoder and one-to-one matching (from the two reviewers), paired bootstrap, noise ceiling |

## Main decisions of the author

From energy to patterns. Generator before more real data. No instruments. A review by two different models. Go on without the listening sessions. Annotation with all quota available. v8 as planned instead of a return to v6. Drop melody and special sounds. Freeze v9. Keep the smaller beat network of our own. A repository of its own, documented like a paper.

## What a brief looked like

From the brief for the songs with stems (23 December, shortened, English original):

> Goal: get REAL songs with separated stems and compute exact labels for "something joins", "something drops out" and "the pattern changes" from them. Do the work yourself, start no subagents. NEVER git commit or push.
>
> Read first: [common rules; how events are defined; how partially labelled songs are already trained; your set must fit that path]
>
> Why: on real music our model finds only a third of the joins and a fifth of the drop-outs; the user hears more of them than we mark, as clear single events. The only real-music labels so far come from a listening language model that itself overlooks more than half [...]
>
> 1. SOURCES. Check on the live pages [...] For each: licence (quote the clause that matters, URL, date), whether training a model whose WEIGHTS are later shipped [...] is allowed / unclear / forbidden [...] If a licence forbids training outright, do not use that set.
>
> 2. LABELS. [...] short rests, note gaps, reverb tails, bleed and breaths are not events [...]

From the brief for an attack on a plan (24 December):

> Your job is to argue. (1) Where does the plan miss what the user asked for? (2) Which claims [...] contradict each other or rest on weak measurements? Recompute one or two if you doubt them. [...] (5) Name the single most likely way this fails like the melody did, and the earliest test that would show it.

From the common brief for all agents of the generator:

> Resumability (sessions have died mid-work before): keep [your status file] current: what is done, what is running, exact commands to resume. [...] Report back: what you built, key design decisions, measured numbers, open problems, exact commands. Be honest about what you could not verify.

From the instructions for the annotating language model:

> If audio input stops working, STOP and report the exact message. Never fill in annotations from signal analysis or the image alone.

## Models used

| role | model |
|---|---|
| lead agent, first conversation | Claude Fable 5.2 (146 runs), Claude Opus 5.6 (104), Claude Opus 5.5 (32), GPT-6.3 Astra (3) |
| delegated tasks | Claude Opus 5.5 / 5.6 (69), GPT-6.3 Astra (31), Claude Fable 5.2 (23), Claude Haiku 5.5 (3), smaller GPT models that failed the listening test (4) |
| taking stock, v9.1, this repository | Claude Opus 5.6 |

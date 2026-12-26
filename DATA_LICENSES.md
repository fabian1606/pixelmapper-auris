# Licences of the training data, and what is open

This is our reading, not legal advice. Checked on 25 December 2026: *live* means read on the page of the source, *local* means taken from files that came with the data. Credits for every song: [ATTRIBUTION.csv](ATTRIBUTION.csv).

**In short.** The data allows a non-commercial release of the weights in our reading, with two doubts that should be cleared first: the Harmonix spectrograms and the annotations by a commercial language model. The cautious licence for the
weights is **CC BY-NC-SA 4.0**, and it is the one we chose. A permissive release is not possible with this training set.

## Sources

| source | songs | licence | verdict for non-commercial weights |
|---|---:|---|---|
| Harmonix Set, mel spectrograms | 730 | own text: "agrees not to modify, reverse engineer, disassemble, or decompile" (local) | **doubtful**, see 1 |
| Harmonix Set, beats and sections | 730 | MIT (live) | fine |
| Free Music Archive | 1 489 | per song, see below (local; of 8 pages checked live, 7 agree and one no longer exists) | fine |
| Songs with stems | 302 | per song, see below (115 of 115 archive.org items confirmed live) | fine, some weak spots, see 4 |
| RWC Music Database and annotations | 150 | CC BY-NC 4.0 (live) | fine |
| Sample packs of the generator | – | CC0, CC BY, CC BY-SA 3.0 (local, checked live on 19 December) | fine |
| Groove MIDI | – | CC BY 4.0 (live) | fine |
| Beat This, used as teacher for beats | – | MIT for code and weights (live) | fine |
| Annotations by GPT-6.3 Astra | 467, and 947 through the teacher | OpenAI terms of use | **doubtful**, see 2 |

Licences of the 1 791 songs from FMA and with stems: CC BY-NC-SA 1 296, BY-NC 203, BY 199, BY-SA 93. None with ND, none unknown.

## Open before publishing

1. **Harmonix spectrograms.** The licence text that comes with them forbids to modify the material and contains no sentence that grants a use. They were published for research exactly like this, and other projects train on them. Ask the maintainer. Training without them would concern both networks: `grid` learns from them directly, and the line of teachers of `pattern` starts
   with a model trained on them.
2. **Annotations by a commercial language model.** Annotated by GPT-6.3 Astra; OpenAI's terms apply, and users have to judge this themselves. The terms forbid to use output "to develop models that compete with OpenAI". A 2.9-million-parameter model that outputs a tension curve and beats does not generate text or audio, so in our reading it does not compete; the word is not defined, though.
   77 % of the real songs of `pattern` depend on these labels, directly or through the teacher. `grid` has none.
3. **ShareAlike without NonCommercial.** 93 songs are CC BY-SA. That licence cannot be met together with CC BY-NC-SA. Cleanest: leave them out at the next training. The same holds, in the cautious reading, for one drum kit (AVL, CC BY-SA 3.0) used in 297 generated tracks.
4. **Rights behind some uploads.** 50 stem songs are fan uploads of officially CC-licensed albums; some remixes use other people's vocals; the 50 jazz recordings are standards whose composition the licence does not cover.
5. **"Non-commercial" has to stay true** wherever the weights are used.

Creative Commons' own cautious view is that models trained on ShareAlike works and shared publicly should carry the same licence, and that NonCommercial covers all stages from training to sharing: <https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/>. Whether weights are an adaptation of the music at
all is not settled.

## What would remain for other licences

| goal | songs to leave out |
|---|---|
| permissive (MIT, Apache, CC BY) | 1 742 of 2 671 (65 %); with the Harmonix spectrograms 2 472 (93 %) |
| without ShareAlike | 1 389 (52 %); with the Harmonix spectrograms 2 119 (79 %) |

The teachers would have to be trained again as well, because the restriction travels through their labels.

## What may be published besides the weights

| | |
|---|---|
| yes, with credits | song lists, labels computed from stems, beats from Beat This, generated tracks with their labels, all code |
| better wait for 1 and 2 | annotations of the language model, answers of the teacher |
| no | audio, mel spectrograms of the songs, own recordings of commercial music |

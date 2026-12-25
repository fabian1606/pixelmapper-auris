"""What a stem file is, judged from its name: instrument group, left / right halves, and files that are not stems."""

from __future__ import annotations

import os
import re

# Files that contain several other stems again (mixes, busses, instrumentals) or no part of the song.
NOT_A_STEM = re.compile(
    r"(^|[^a-z])(re?mix(es|ed)?|mix(down|es)?|(pre-?)?master(ed|s)?( section)?|instrum(ental)?s?|off[ -]?vocal|karaoke|full( song| mix| track)|bus|buss|group|"
    r"sum|stereo out|(?<![0-9])2[ -]?track(?![ 0-9])|preview|demo|everything|all|acapp?ell?a|click ?track|^click$|count ?in|metronome|premaster|no ?vox|minus)([^a-z]|$)|[^a-z](flac|mp3|wav)$", re.I)
GROUPS = (
    ("fx", r"(^|[^a-z])crash"),  # single cymbal hits: a one-off, never a join
    ("vocals", r"vo(x|c|ice|cal)|(^|[^a-z])(l|b|bg|lead |back(ing|ground)? ?)?vo?x|choir|chorus vo|sing(er|ing)|(^|[^a-z])rap|pell|adlib|scream|whisper|verse vo|gang ?m|chant|babble|speech|spoken|(^|[^a-z])(voz|voces|coros?|verso|estribillo)([^a-z]|$)"),
    ("drums", r"drum|kick|(^|[^a-z])(bd|sd|sn|hh|oh[lr]?|kik|kck|clp|cym)([^a-z]|$)|snare|hi-?hat|(^|[^a-z])hats?|cymb|(^|[^a-z])toms?|clap|perc|(^|[^a-z])beats?|break|ride([^a-z]|$)|shak(er|e)|tamb|conga|bongo|"
              r"overhead|rimshot|(^|[^a-z])rim|taiko|cowbell|triangle|stick|cajon|djembe|tabla|clack|tick|(^|[^a-z])snr|tr-?[89]|shkr|hats|(^|[^a-z])(bata|bater|bombo|caja|pandereta|palmas)|groove kit|(^|[^a-z])kit([^a-z]|$)|(^|[^a-z])floor|(^|[^a-z])rack([^a-z]|$)"),
    ("lead", r"trumpet|trombone|(^|[^a-z])sax|clarinet|flute|oboe|harmonica|(^|[^a-z])(horns?|brass|solo|lead|melody|melodic)([^a-z]|$)"),  # play in phrases, like a voice
    ("bass", r"bass|(^|[^a-z])bajos?([^a-z]|$)|(^|[^a-z])sub([^a-z]|$)|reese|808|contrabass|(^|[^a-z])bs([^a-z]|$)"),
    ("fx", r"(^|[^a-z])s?fxs?|riser|sweep|impact|whoosh|noise|atmos|ambien|uplift|downlift|vinyl|crackle|foley|field rec"),
)
SIDE = re.compile(r"([ ._-]+)(l|r|left|right)$", re.I)


def is_stem(name: str) -> bool:
    """False for mixes, busses and the like."""
    return not NOT_A_STEM.search(clean(name))


def clean(name: str) -> str:
    """File name without folder, extension and underscores."""
    return re.sub(r"[_]+", " ", os.path.splitext(os.path.basename(name))[0])


def group_of(name: str) -> str:
    """drums / bass / vocals / lead / fx / other."""
    n = clean(name)
    for g, pat in GROUPS:
        if re.search(pat, n, re.I):
            return g
    return "other"


def pair_sides(names: list[str]) -> dict[str, list[str]]:
    """stem id -> its files; "<x>.L" and "<x>.R" (or _l / _r, left / right) are one stem."""
    stems = {n: re.sub(r"\.(wav|flac|mp3|aiff?|ogg)$", "", os.path.basename(n), flags=re.I) for n in names}
    bases: dict[str, list[str]] = {}
    for n, s in stems.items():
        m = SIDE.search(s)
        bases.setdefault(s[: m.start()] if m else s, []).append(n)
    out: dict[str, list[str]] = {}
    for b, fs in bases.items():
        sided = [f for f in fs if SIDE.search(stems[f])]
        if len(sided) == 2:
            out[b] = sided
            for f in fs:
                if f not in sided:
                    out[b + " (c)"] = [f]
        else:
            for f in fs:
                out[stems[f]] = [f]
    return out

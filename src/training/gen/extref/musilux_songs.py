"""Which song belongs to which MusiLux show, and how we know.

Confidence levels:
  "named"   title and artist are given by the dataset authors in metadata/songs.csv
  "likely"  the show file itself names the song (timecode / sequence name); the artist is
            inferred, the exact recording (studio / live arrangement) is unknown
  "hint"    a name in the show file that may be a song title; not enough to find the recording
Shows without an entry are unidentified.
"""

# The 15 shows of one concert: timecodes named "<song> <n>H" (one hour of timecode per song),
# one cue is named "...MUMA FADER", and three titles match songs of the Chinese band Muma
# (木马): "Feifei Run" and the album "Jelly Empire" (果冻帝国), first single "没有声音的房间"
# (a room without sound). Web search 2026-12-21; the remaining titles were not checked one by one.
MUMA = "木马 (Muma), band inferred"
MUMA_EVIDENCE = "timecode named '{name}' in the show file; band inferred from song titles + cue 'MUMA FADER'"

LIKELY = {
    "madong": "Ma Dong Is A Bad Guy", "dont_talk": "Dont Talk Tonight", "feizhu": "Pig Is Dancing In The Sky",
    "feifeirun": "FeiFei Run", "darkstar": "He is a Dark Star", "kingold": "King Of The Old City",
    "houlai": "Hou Lai", "dancestep": "Dance Step", "purity": "Purity", "lovelikehoney": "Love Like Honey",
    "jellykindom": "Jelly Kingdom", "nosound": "No Sound Room", "howyoudance": "How You Dance",
    "losther": "I Lost Her", "loselove": "Never Lose Our Love",
}

HINTS = {
    "kill_it": ("Killin' It Girl", "j-hope? (artist guessed from the title)",
                "timecode named 'killin it Girl', cue 'No.5 Killin'It Gril'; no cue data in the dataset"),
    "Real_World": (None, None, "file name 'Real_World', timecode named '20251021', cue 'No.8 Up' — not enough"),
    "show1": (None, None, "timecodes named 'BORN TO FIGHT' and '520...' — not enough"),
    "wenzhou": (None, None, "the main program is an unnamed 'Light show'; 7 further programs carry song titles in "
                            "pinyin (e.g. 'deng ni deng le na me jiu', 'HONG ZAO SHU', 'JIA XIANG DE YUE LIANG')"),
    "lianyungang": (None, None, "28 programs '1.1' … '8.3' + 'SHOW' of one event; no titles"),
    "zhujiang": (None, None, "programs 'SHOW 2016/2017/2019/2023' of a recurring light show; no titles"),
    "jiangxinyu": (None, None, "programs named by date / version ('2019.1.1', 'wu ren ban'); no titles"),
}


def identify(show: str, csv_rows: dict[str, dict]) -> dict:
    """Title, artist, confidence and evidence for one show."""
    # A validation program "<show>_<genre>" is the same program as "<show>": use either row.
    for name, row in csv_rows.items():
        if (name == show or name.rsplit("_", 1)[0] == show) and row.get("title"):
            return {"title": row["title"], "artist": row.get("artist") or None, "confidence": "named",
                    "evidence": f"metadata/songs.csv row '{name}' (dataset authors)"}
    if show in LIKELY:
        return {"title": LIKELY[show], "artist": MUMA, "confidence": "likely",
                "evidence": MUMA_EVIDENCE.format(name=LIKELY[show])}
    if show in HINTS:
        title, artist, evidence = HINTS[show]
        return {"title": title, "artist": artist, "confidence": "hint", "evidence": evidence}
    return {"title": None, "artist": None, "confidence": "none", "evidence": "no name in the show file"}

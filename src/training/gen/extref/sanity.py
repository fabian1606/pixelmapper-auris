"""Print how many tracks and reference events exist per source and type.

Usage (repo root): $PY src/training/gen/extref/sanity.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

from gen.extref.load import count_events, load_musilux, load_ssme  # noqa: E402


def describe(name: str, tracks: list) -> None:
    """One block per source: tracks, audio, hours, events per type."""
    with_audio = sum(1 for t in tracks if t.audio_path)
    hours = sum(t.duration_s or 0 for t in tracks) / 3600
    print(f"{name}: {len(tracks)} tracks, {with_audio} with audio, {hours:.1f} h")
    for kind, n in count_events(tracks).items():
        print(f"    {kind:14s} {n}")


def main() -> None:
    ssme = load_ssme(include_comments=True)
    describe("ssme", ssme)
    print(f"    tracks with expert labels: {sum(1 for t in ssme if t.events_of('drop', 'build', 'break'))}")
    describe("musilux (one program per show)", load_musilux())
    describe("musilux (identified songs only)", load_musilux(identified_only=True))
    describe("musilux (every distinct program)", load_musilux(primary_only=False))


if __name__ == "__main__":
    main()

"""Live music analysis for stage light: tension, moments of change, beat and bar.

    from music_cue import CueModel
    result = CueModel.load("model").analyze("song.wav")
    result.curves["tension"]          # one value per frame, 21.5 frames per second
    result.events                     # [Event(time, type, probability, size), ...]
    result.beats                      # [Beat(time, in_bar, bar, meter), ...]

Everything is causal: the result at time t depends on the audio up to t only. `CueModel.stream(rate)` takes live audio.
"""

from .analyzer import Analysis, CueModel, Event, Stream
from .bars import BarTracker, Beat

__all__ = ["Analysis", "BarTracker", "Beat", "CueModel", "Event", "Stream"]

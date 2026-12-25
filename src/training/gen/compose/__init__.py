"""Composition side of the synthetic music generator.

`compose(genre, seed) -> Score` builds a complete, deterministic track from a
genre template (see README.md in this folder and ../LABELS.md for the label
model). The heavy lifting lives in `composer.py`; this module only re-exports.
"""

from gen.compose.composer import GENRES, compose

__all__ = ["GENRES", "compose"]

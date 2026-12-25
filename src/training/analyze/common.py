"""
Shared paths and the "one heavy job at a time" lock of the offline analyzer.

Every module of `src/training/analyze/` imports its paths from here so
outputs always land under the gitignored `data/analyze/`.

The user works on this Mac (M3 Pro, 16 GB) while the analyzer runs, so only
one heavy job (Demucs / RoFormer separation, beat_this, transcription, big
embedding models) may run at a time. Wrap every heavy step in
`with heavy_lock("what"):` — a second process blocks until the first is done.
"""
import contextlib
import fcntl
import os
import time

# ── Paths ────────────────────────────────────────────────────────────────────

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SAMPLES = os.path.join(ROOT, "data")
OUT = os.path.join(SAMPLES, "analyze")
CACHE = os.path.join(OUT, "cache")          # per-track intermediate results (stems, grids, ...)
LABELS = os.path.join(OUT, "labels")        # final per-track label files
LOCK_PATH = os.path.join(OUT, ".heavy.lock")


def track_cache(track_id: str) -> str:
    """Return (and create) the cache directory of one track."""
    path = os.path.join(CACHE, track_id)
    os.makedirs(path, exist_ok=True)
    return path


# ── Heavy-job lock ───────────────────────────────────────────────────────────


@contextlib.contextmanager
def heavy_lock(what: str):
    """Block until no other analyzer process runs a heavy job, then hold the lock.

    Uses an advisory `flock` on `data/analyze/.heavy.lock`; the
    lock is released automatically when the process dies, so a crashed job
    never blocks the next one. The file content names the current holder.
    """
    os.makedirs(OUT, exist_ok=True)
    with open(LOCK_PATH, "a+") as handle:
        started = time.time()
        fcntl.flock(handle, fcntl.LOCK_EX)
        waited = time.time() - started
        if waited > 1:
            print(f"[lock] waited {waited:.0f}s for heavy lock ({what})", flush=True)
        handle.seek(0)
        handle.truncate()
        handle.write(f"{os.getpid()} {what} {time.strftime('%H:%M:%S')}\n")
        handle.flush()
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)

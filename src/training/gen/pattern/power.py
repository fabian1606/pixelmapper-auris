"""Long runs on a laptop: training waits while the Mac runs on battery and keeps it awake while plugged in."""

from __future__ import annotations

import os
import subprocess
import sys
import time


def on_ac() -> bool:
    """True when the Mac is plugged in (or the state is unknown, e.g. on another system)."""
    try:
        return "AC Power" in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=10).stdout.split("\n")[0]
    except (OSError, subprocess.TimeoutExpired):
        return True


def keep_awake() -> None:
    """No sleep as long as this process lives and the Mac is plugged in (`-s` has no effect on battery)."""
    if sys.platform == "darwin":
        subprocess.Popen(["caffeinate", "-s", "-i", "-w", str(os.getpid())])


def wait_for_ac() -> float:
    """Blocks while on battery; returns the seconds waited."""
    t0 = time.time()
    if on_ac():
        return 0.0
    print(f"[power] on battery, waiting for the charger ({time.strftime('%H:%M')})", flush=True)
    while not on_ac():
        time.sleep(20)
    print(f"[power] plugged in, going on ({time.strftime('%H:%M')})", flush=True)
    return time.time() - t0

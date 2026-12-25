"""Full-track evaluation of a probe model on a list of cached tracks."""

from __future__ import annotations

import torch

from gen.probe.common import HEADS
from gen.probe.probe_data import iter_full_tracks
from gen.probe.probe_metrics import summarize, track_counts


@torch.no_grad()
def evaluate_tracks(model: torch.nn.Module, tracks: list, device: torch.device, batch_size: int = 8,
                    n_boot: int = 2000) -> dict:
    """Runs the causal model over every full track (end padded) and returns
    {"per_track": {track: counts}, "summary": metric summary}."""
    model.eval()
    per_track = {}
    for group, mel in iter_full_tracks(tracks, device, batch_size):
        out = model(mel)
        probs = {k: torch.sigmoid(out[k]).float().cpu().numpy() for k in HEADS}
        for b, tr in enumerate(group):
            n = tr.length
            per_track[tr.name] = track_counts({k: v[b, :n] for k, v in probs.items()}, tr.labels, tr.fps)
    return {"per_track": per_track, "summary": summarize(list(per_track.values()), n_boot)}

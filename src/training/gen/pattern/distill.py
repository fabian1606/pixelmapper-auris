"""Labels from the offline teacher for songs nobody has annotated (knowledge distillation).

`label`: runs a teacher (train_large.py --both-ways) over the songs of fma_more.py and stores its answers.
`load_taught`: these songs as training tracks; the answers travel in the label columns COL["teach"].
`taught_loss`: the live network learns the teacher's probabilities, not yes / no: a doubtful moment stays doubtful.
`gate`: may this teacher label songs at all? It must beat the live model of the day on the validation songs.

Usage (repo root): PATTERN_SET=v4 $PY src/training/gen/pattern/distill.py --teacher t1 [--against v8-pattern]
Exit code 3 = the teacher is not good enough, nothing is labelled.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from gen.pattern.agc import agc_logmel
from gen.pattern.common import CHANNELS, DATA, N_OUT, RUNS, SL_EVENT, SL_FRAME, SL_REG, SL_SAL, SL_STATE
from gen.pattern.fma_more import MEL
from gen.pattern.pattern_data import COL, N_ALL, PTrack

STORE = DATA / "external" / "teacher"
N_TEACH = N_OUT + 1  # with suspense
COL["teach"] = slice(N_ALL, N_ALL + N_TEACH)
TEN = CHANNELS.index("tension")
MARGIN = {"tension_r": 0.05, "switch": 0.0, "release": 0.0}  # how much better on the validation songs


def best_of(run: str) -> dict:
    """Validation metrics of the stored checkpoint of a train_large.py run."""
    return torch.load(RUNS / run / "final.pt", map_location="cpu", weights_only=False)["config"]["best"]


def gate(teacher: str, against: str) -> bool:
    """Is the teacher clearly better than the live model (same validation songs)?"""
    a, b = best_of(teacher), best_of(against)
    ok = all(a[k] >= b[k] + m for k, m in MARGIN.items())
    print(f"[distill] {teacher} against {against}: " + ", ".join(f"{k} {a[k]:.3f} / {b[k]:.3f}" for k in MARGIN) + f" -> {'good enough' if ok else 'NOT good enough'}", flush=True)
    return ok


@torch.no_grad()
def label(teacher: str) -> int:
    """Stores the teacher's answers for every song of fma_more.py; returns how many there are."""
    from gen.pattern.pattern_model import load_checkpoint, probabilities

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    net = load_checkpoint(str(RUNS / teacher / "final.pt"), dev)[0]
    out = STORE / teacher
    out.mkdir(parents=True, exist_ok=True)
    files = [p for p in sorted(MEL.glob("*.npz")) if ".tmp" not in p.name]
    for i, p in enumerate(files, 1):
        path = out / p.name
        if not path.exists():
            with np.load(p) as z:
                mel = agc_logmel(z["mel"])
            pad = -len(mel) % 8
            q = net(torch.from_numpy(np.pad(mel, ((0, pad), (0, 0))).astype(np.float32))[None].to(dev))
            prob = probabilities(q)[0, :, : len(mel)].float().cpu().numpy()
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, prob=np.round(prob * 255).astype(np.uint8))
            os.replace(tmp, path)
        if i % 200 == 0:
            torch.mps.empty_cache()
            print(f"[distill] {i}/{len(files)}", flush=True)
    return len(files)


def load_taught(teacher: str) -> list[PTrack]:
    """Songs with the teacher's answers."""
    out = []
    for p in sorted((STORE / teacher).glob("*.npz")):
        if ".tmp" in p.name or not (MEL / p.name).exists():
            continue
        with np.load(MEL / p.name) as z:
            mel = z["mel"]
        with np.load(p) as z:
            prob = z["prob"].T
        lab = np.zeros((len(mel), N_ALL + N_TEACH), np.uint8)
        lab[:, COL["teach"]] = prob[: len(mel)]
        out.append(PTrack(f"taught-{p.stem}", mel, lab, False))
    return out


def taught_loss(z: torch.Tensor, lab: torch.Tensor, low: float) -> torch.Tensor:
    """z (B, N_TEACH, T) logits of the live network against the teacher's probabilities."""
    q = lab[:, :, COL["teach"]].float().transpose(1, 2) / 255
    ev = (F.binary_cross_entropy_with_logits(z[:, SL_EVENT], q[:, SL_EVENT], reduction="none") * (1 + 4 * q[:, SL_EVENT])).mean() * 2.5
    fade = F.binary_cross_entropy_with_logits(z[:, SL_FRAME], q[:, SL_FRAME])
    sal = (F.smooth_l1_loss(torch.sigmoid(z[:, SL_SAL]), q[:, SL_SAL], beta=0.1, reduction="none") * q[:, SL_EVENT]).mean() * 5
    state = -(q[:, SL_STATE] * F.log_softmax(z[:, SL_STATE], 1)).sum(1).mean()
    p, t = torch.sigmoid(z[:, SL_REG]), q[:, SL_REG]
    reg = F.smooth_l1_loss(p, t, beta=0.1, reduction="none").mean() * 10
    a, b = torch.sigmoid(z[:, TEN]), q[:, TEN]
    ten = (F.smooth_l1_loss(a, b, beta=0.1, reduction="none") * (1 + 3 * (b > 0.05)) * torch.where(a < b, low, 1.0)).mean()
    sus = F.smooth_l1_loss(torch.sigmoid(z[:, N_OUT]), q[:, N_OUT], beta=0.1)
    return ev + 0.5 * fade + sal + 0.5 * state + reg + 10 * ten + 5 * sus


def main() -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--against", default="v8-pattern")
    ap.add_argument("--force", action="store_true", help="label although the gate says no")
    args = ap.parse_args()
    if not gate(args.teacher, args.against) and not args.force:
        return 3
    print(f"[distill] {label(args.teacher)} songs labelled by {args.teacher}")
    (STORE / args.teacher / "about.json").write_text(json.dumps({"teacher": best_of(args.teacher), "against": args.against}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

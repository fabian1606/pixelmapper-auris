"""Merge the user's existing light marks into the review store.

His ~30 marks on his own recordings (data/tracker/marks/<rec>.json) are the same kind
of label as the review question "Would you change the light here?" answered with yes. Each mark
becomes one record in feedback/review/imported-light-marks/<recording>-<mark id>.json with its
provenance (file, tag, label, who set it), the song's split, and what every model version says at
that spot. Idempotent: an existing file is never rewritten. Marks are positives only — there is no
"no" among them — so they measure recall of light-worthy moments, not precision.

Usage (repo root):
    $PY src/training/gen/pattern/import_marks.py --runs v3-mix-long gen-a mix-b v3-gen v3-mix [--feedback-dir <test folder>]
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import json
import time
from pathlib import Path

from gen.pattern import review_split as SP
from gen.pattern import review_store as RS
from gen.pattern.common import FEEDBACK, SAMPLES
from gen.pattern.infer import load_pred, pred_path
from gen.pattern.review_candidates import thresholds
from gen.pattern.review_rules import vote

FOLDER = "imported-light-marks"


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--feedback-dir", default=None)
    args = ap.parse_args(argv)
    out = RS.answers_dir(Path(args.feedback_dir) if args.feedback_dir else FEEDBACK) / FOLDER
    out.mkdir(parents=True, exist_ok=True)
    thrs = {r: thresholds(r) for r in args.runs}
    split = SP.load_split()
    written = skipped = 0
    for path in sorted((SAMPLES / "tracker" / "marks").glob("*.json")):
        doc = json.loads(path.read_text())
        rec_id = path.stem
        tags = {t["id"]: t.get("label", t["id"]) for t in doc.get("tags", [])}
        probs = {r: load_pred(r, rec_id) for r in args.runs if pred_path(r, rec_id).exists()}
        for m in doc.get("marks", []):
            target = out / f"{rec_id}-{m['id']}.json"
            if target.exists():
                skipped += 1
                continue
            mark = {"t": round(float(m["t"]), 2)}
            votes = {r: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in vote("light", p, thrs[r], mark).items() if k != "margin"}
                     for r, p in probs.items()}
            record = {"schema": RS.SCHEMA, "id": f"mark-{rec_id}-{m['id']}", "item": None, "session": "imported", "track": rec_id,
                      "genre": "recording", "question": "light", "mark": mark, "answer": "yes", "reason": "light_mark", "p": None,
                      "split": SP.split_of(rec_id, split), "votes": votes, "best": args.runs[0],
                      "source": {"file": str(path.relative_to(SAMPLES)), "tag": m["tag"], "label": tags.get(m["tag"], m["tag"]),
                                 "set_by": m.get("source") or ("model " + m["model"] if m.get("model") else "hand"),
                                 "edited": bool(m.get("edited")), "marks_updated": doc.get("updatedAt")},
                      "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
            tmp = out / f".{m['id']}.tmp"
            tmp.write_text(json.dumps(record, indent=1, ensure_ascii=False))
            os.link(tmp, target)  # never replaces an existing record
            os.unlink(tmp)
            written += 1
    print(f"[marks] {written} light marks imported, {skipped} already there -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

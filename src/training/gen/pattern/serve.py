"""Local server of the pattern viewer.

* static files below data/ with HTTP Range support (audio
  seeking; `python -m http.server` ignores Range, so Chrome cannot seek)
* GET  /api/feedback/<track>   stored judgements of a track
* PUT  /api/feedback/<track>   replace them (validated, atomic write; feedback.py)
* GET  /api/review/session?n=25  a review session (review_store.build_session)
* POST /api/review/answer      one answer -> its own new file (append-only)
* GET  /api/review/foundation  state and next block of the two-hour foundation session (review_foundation.py)
* POST /api/review/tap         one tap-along take -> its own new file (append-only)
* GET  /api/review/stats       counts and agreement per model version (dashboard)
* POST /api/loops/votes        votes of the loop light test -> its own new file in gen/loops/votes/
* GET/POST /api/live/<action>   live analysis (live_engine.py): start, push (float32 PCM), poll, run, stop
* /                            redirects to the page /gen/pattern/view/  (review mode: /gen/pattern/view/review.html)

Usage (repo root):
    nohup $PY src/training/gen/pattern/serve.py > data/gen/logs/pattern-serve.log 2>&1 &
    # -> http://127.0.0.1:4190/gen/pattern/view/
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import argparse
import functools
import json
import re
import time
from pathlib import Path
from urllib.parse import parse_qsl, urlparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from gen.pattern import feedback as FB
from gen.pattern import live_engine as LIVE
from gen.pattern import review_foundation as RF
from gen.pattern import review_store as RS
from gen.pattern import review_tap as TAP
from gen.pattern.common import FEEDBACK, SAMPLES

PORT = 4190
PAGE = "/gen/pattern/view/"
API = re.compile(r"^/api/feedback/([A-Za-z0-9_.-]{1,120})$")
MAX_BODY = 2_000_000


class Handler(SimpleHTTPRequestHandler):
    """Static files with single `bytes=a-b` ranges + the feedback API."""

    # ── API ──────────────────────────────────────────────────────────────────

    def _json(self, code: int, obj: dict) -> None:
        """Sends a JSON response."""
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _live(self, body: bytes) -> None:
        """/api/live/<action>?key=value"""
        url = urlparse(self.path)
        try:
            self._json(200, LIVE.handle(url.path.rsplit("/", 1)[1], dict(parse_qsl(url.query)), body))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            self._json(400, {"error": str(exc)})

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        path, _, query = self.path.partition("?")
        if path.startswith("/api/live/"):
            self._live(b"")
            return
        m = API.match(path)
        if m:
            self._json(200, FB.load(FEEDBACK, m.group(1)))
        elif path == "/api/review/session":
            try:
                n = int(dict(q.split("=") for q in query.split("&") if "=" in q).get("n", RS.SESSION_SIZE))
                table = json.loads((RS.REVIEW / "candidates.json").read_text())
                self._json(200, RS.build_session(table, max(1, min(n, 100)), FEEDBACK))
            except (OSError, ValueError) as exc:
                self._json(500, {"error": f"no review candidates ({exc}); run review_candidates.py"})
        elif path == "/api/review/foundation":
            try:
                self._json(200, RF.state(FEEDBACK))
            except (OSError, ValueError, KeyError) as exc:
                self._json(500, {"error": f"foundation session: {exc}"})
        elif path == "/api/review/stats":
            self._json(200, RS.stats(RS.load_answers(FEEDBACK)))
        elif self.path in ("/", ""):
            self.send_response(302)
            self.send_header("Location", PAGE)
            self.end_headers()
        else:
            super().do_GET()

    def do_PUT(self) -> None:  # noqa: N802
        m = API.match(self.path.split("?")[0])
        n = int(self.headers.get("Content-Length") or 0)
        if self.path.startswith("/api/live/") and 0 <= n <= MAX_BODY:
            self._live(self.rfile.read(n))
            return
        if self.path in ("/api/review/answer", "/api/review/tap") and 0 < n <= MAX_BODY:
            try:
                save = RS.save_answer if self.path.endswith("answer") else TAP.save_take
                self._json(200, save(json.loads(self.rfile.read(n)), FEEDBACK))
            except (ValueError, KeyError, TypeError, OSError) as exc:
                self._json(400, {"error": str(exc)})
            return
        if self.path == "/api/loops/votes" and 0 < n <= MAX_BODY:
            try:
                out = SAMPLES / "gen" / "loops" / "votes"
                out.mkdir(parents=True, exist_ok=True)
                (out / f"{time.strftime('%Y-%m-%d_%H%M%S')}.json").write_text(json.dumps(json.loads(self.rfile.read(n)), indent=1))
                self._json(200, {"ok": True})
            except (ValueError, OSError) as exc:
                self._json(400, {"error": str(exc)})
            return
        if not m or n <= 0 or n > MAX_BODY:
            self._json(400, {"error": "bad request"})
            return
        try:
            self._json(200, FB.save(FEEDBACK, m.group(1), json.loads(self.rfile.read(n))))
        except (ValueError, KeyError, TypeError) as exc:
            self._json(400, {"error": str(exc)})

    do_POST = do_PUT  # noqa: N815

    # ── Static files with Range ──────────────────────────────────────────────

    def send_head(self):
        rng = self.headers.get("Range")
        path = self.translate_path(self.path)
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip()) if rng else None
        if not m or not os.path.isfile(path):
            return super().send_head()
        size = os.path.getsize(path)
        a, b = m.group(1), m.group(2)
        start, end = (int(a), int(b) if b else size - 1) if a else (max(0, size - int(b or 0)), size - 1)
        end = min(end, size - 1)
        if start > end:
            self.send_error(416, "Range not satisfiable")
            return None
        f = open(path, "rb")
        f.seek(start)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        self._remaining = end - start + 1
        return f

    def copyfile(self, source, outputfile) -> None:
        """Copies only the requested range (the default copies to EOF)."""
        left = getattr(self, "_remaining", None)
        if left is None:
            super().copyfile(source, outputfile)
            return
        try:
            while left > 0:
                chunk = source.read(min(65536, left))
                if not chunk:
                    break
                outputfile.write(chunk)
                left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the browser cancelled the range (normal while seeking)
        self._remaining = None

    def end_headers(self) -> None:
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")  # rebuilt data must show up on reload
        super().end_headers()

    def log_message(self, fmt, *args) -> None:
        """Quiet: only errors."""
        if len(args) > 1 and str(args[1])[:1] in "45":
            super().log_message(fmt, *args)


def main(argv: list[str] | None = None) -> int:
    """Serves until interrupted."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--feedback-dir", default=None,
                    help="store judgements here instead of the real folder (automated page checks: never touch the user's files)")
    args = ap.parse_args(argv)
    if args.feedback_dir:
        global FEEDBACK
        FEEDBACK = Path(args.feedback_dir)
        RF.PLAN = FEEDBACK / "foundation_plan.json"  # a test server never touches the real session plan
    handler = functools.partial(Handler, directory=str(SAMPLES))
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as httpd:
        print(f"[serve] http://127.0.0.1:{args.port}{PAGE}  (feedback -> {FEEDBACK})", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())

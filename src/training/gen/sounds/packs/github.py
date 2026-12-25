"""Selective, verified downloads of single files from a pinned GitHub commit.

Large sample repositories (VCSL ~4 GB, VSCO-2-CE) are not cloned: the git
tree of a pinned commit is read once from the GitHub API (cached in the raw
directory), the wanted files are downloaded from raw.githubusercontent.com
and verified against their git blob sha1.
"""

from __future__ import annotations

import gzip
import json
import os
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from gen.sounds.download import USER_AGENT, download
from gen.sounds.packs.base import Pack
from gen.sounds.packs.sfzpack import SfzZipPack

# Committed git trees of pinned commits (see `GitHubTreePack.tree`).
_TREES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "trees")


class GitHubTreePack(Pack):
    """Pack whose files come from one GitHub repo at a pinned commit."""

    repo = ""  # "owner/name"
    commit = ""  # pinned commit sha (reproducible)

    def tree(self, raw: str) -> list[dict]:
        """Blob entries {path, sha, size} of the pinned commit (cached)."""
        # A committed copy (trees/<owner>-<repo>-<commit12>.json.gz) avoids the
        # GitHub API rate limit (60 requests/h without a token).
        committed = os.path.join(_TREES, f"{self.repo.replace('/', '-')}-{self.commit[:12]}.json.gz")
        if os.path.exists(committed):
            with gzip.open(committed, "rt") as fh:
                return [e for e in json.load(fh)["tree"] if e["type"] == "blob"]
        cache = os.path.join(raw, f"tree-{self.commit[:12]}.json")
        if not os.path.exists(cache):
            url = f"https://api.github.com/repos/{self.repo}/git/trees/{self.commit}?recursive=1"
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"})
            if os.environ.get("GITHUB_TOKEN"):  # optional, raises the rate limit
                req.add_header("Authorization", f"Bearer {os.environ['GITHUB_TOKEN']}")
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.load(resp)
            if data.get("truncated"):
                raise RuntimeError(f"{self.repo}: git tree truncated")
            os.makedirs(raw, exist_ok=True)
            with open(cache + ".tmp", "w") as fh:
                json.dump(data, fh)
            os.replace(cache + ".tmp", cache)
        with open(cache) as fh:
            data = json.load(fh)
        return [e for e in data["tree"] if e["type"] == "blob"]

    def wanted(self, path: str) -> bool:
        """Whether a repo path is needed (override per pack)."""
        raise NotImplementedError

    def fetch(self, root: str | None = None) -> str:
        """Download every wanted file into raw/<pack>/files/<repo path>."""
        from gen.sounds import paths

        raw = paths.raw_dir(self.name, root)
        entries = [e for e in self.tree(raw) if self.wanted(e["path"])]
        print(f"[{self.name}] {len(entries)} files from {self.repo}@{self.commit[:10]}", flush=True)

        def one(e: dict) -> None:
            """Download + verify one blob (skipped when already present)."""
            url = f"https://raw.githubusercontent.com/{self.repo}/{self.commit}/" + urllib.parse.quote(e["path"])
            download(url, os.path.join(raw, "files", e["path"]), f"gitsha1:{e['sha']}", quiet=True)

        # Several connections: raw.githubusercontent.com is slow per connection.
        with ThreadPoolExecutor(max_workers=12) as ex:
            for n, _ in enumerate(ex.map(one, entries)):
                if n % 100 == 0:
                    print(f"[{self.name}] downloaded {n}/{len(entries)}", flush=True)
        return raw


class SfzGitHubPack(SfzZipPack):
    """SFZ library stored as plain files in a GitHub repo (no release zip)."""

    repo = ""
    commit = ""

    def _fetch_files(self, xdir: str, want) -> None:
        """Download the wanted repo files (git-blob verified) into `xdir`."""
        gh = GitHubTreePack()
        gh.name, gh.repo, gh.commit = self.name, self.repo, self.commit
        entries = [e for e in gh.tree(os.path.dirname(xdir)) if want(e["path"])]

        def one(e: dict) -> None:
            url = f"https://raw.githubusercontent.com/{self.repo}/{self.commit}/" + urllib.parse.quote(e["path"])
            download(url, os.path.join(xdir, e["path"]), f"gitsha1:{e['sha']}", quiet=True)

        print(f"[{self.name}] {len(entries)} files from {self.repo}@{self.commit[:10]}", flush=True)
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(one, entries))

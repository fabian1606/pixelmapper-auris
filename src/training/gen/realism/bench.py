"""Benchmark orchestration: inputs -> extraction -> comparisons -> report dict.

Comparisons (each per genre, plus pooled discriminators):
  <set>|fma            generated (beat_this grid) vs FMA (beat_this grid), all
                       features; distances vs FMA split a, baseline FMA b vs a
  <set>|harmonix       generated (ground-truth grid) vs Harmonix (human grid),
                       mel features only; distances vs Harmonix half a,
                       baseline Harmonix half b vs a
  fma_a|fma_b          real vs real baseline (discriminator should be ~50 %)
  harmonix_a|harmonix_b
  fma|harmonix         source gap on mel features (different recordings,
                       different grids: tracker vs human)
  sanity (--sanity):   click|fma, click|harmonix (synthetic quantised loops),
                       fma~shuffle0|fma, fma~loop4|fma, harmonix~shuffle0|harmonix,
                       harmonix~loop4|harmonix (transformed real tracks)
"""

from __future__ import annotations

import hashlib
import os
import pickle
import time
from dataclasses import dataclass

import numpy as np

from gen.realism import sources as src
from gen.realism.dataset import Side, build_rows, feature_space, half_split, select
from gen.realism.discrim import discriminate
from gen.realism.distances import Embedding, compare
from gen.realism.extract import CACHE_DIR, extract_all
from gen.realism.fakes import make_click_set
from gen.realism.feats import registry_version
from gen.realism.findings import build as build_findings
from gen.realism.groups import GROUPS, restrict
from gen.realism.profile import profile

ALL = ("m.", "a.")
MEL = ("m.",)
NO_GRID = ("pattern", "production")
CLICK_DIR = os.path.join(src.BENCH_DIR, "fixtures", "click")

# ── Comparison spec ──────────────────────────────────────────────────────────


@dataclass
class Comparison:
    """a vs b for the discriminators; a vs ref (+ baseline vs ref) for distances."""

    name: str
    a: Side
    b: Side
    prefixes: tuple[str, ...]
    ref: Side | None = None  # distance reference (defaults: no distances)
    baseline: Side | None = None  # real side compared to `ref` at the same n
    kind: str = "gen"  # gen | baseline | sanity
    segments: bool = True
    cnn: bool = False
    groups: tuple[str, ...] = GROUPS  # feature groups used (no "grid" when grid sources differ)

    def space(self, sides: list[Side], segments: bool = False) -> dict:
        """Shared feature space of the sides, limited to this comparison's groups."""
        return restrict(feature_space(sides, self.prefixes, segments=segments), self.groups)


def _split_fma(fma: Side) -> tuple[Side, Side]:
    """Manifest splits a / b (falls back to a group-hash split)."""
    a = Side("fma_a", [r for r in fma.rows if r.split == "a"])
    b = Side("fma_b", [r for r in fma.rows if r.split == "b"])
    if len(a) < 3 or len(b) < 3:
        a, b = half_split(fma, "fma")
    return a, b


def build_comparisons(rows, gen_sets: list[str], sanity: bool, hx_sources: set[str] | None = None) -> list[Comparison]:
    """All comparisons that the available data supports. `hx_sources`: Harmonix
    songs whose form the generator copied; they leave the real side of the
    generated-vs-Harmonix comparisons (the baselines keep them)."""
    fma = select(rows, "fma", "fma", "tracked")
    hx = select(rows, "harmonix", "harmonix", "human")
    fa, fb = _split_fma(fma)
    ha, hb = half_split(hx, "hx")
    comps: list[Comparison] = []
    sets = list(gen_sets) + (["click"] if sanity else [])
    for s in sets:
        gt_tr = select(rows, s, f"gen:{s}", "tracked")
        gt_gt = select(rows, s + "(gt)", f"gen:{s}", "gt")
        kind = "sanity" if s == "click" else "gen"
        if len(gt_tr) and len(fma):
            comps.append(Comparison(f"{s}|fma", gt_tr, fma, ALL, ref=fa, baseline=fb, kind=kind, cnn=True))
        if len(gt_gt) and len(hx):
            hx_ind = Side(hx.name, [r for r in hx.rows if r.key.split("/", 1)[1] not in (hx_sources or set())])
            comps.append(Comparison(f"{s}|harmonix", gt_gt, hx_ind, MEL, ref=ha, baseline=hb, kind=kind, cnn=True,
                                    groups=NO_GRID))  # generator ground truth vs human grid
    if len(fma):
        comps.append(Comparison("fma_a|fma_b", fa, fb, ALL, kind="baseline", cnn=True))
    if len(hx):
        comps.append(Comparison("harmonix_a|harmonix_b", ha, hb, MEL, kind="baseline", cnn=True))
    if len(fma) and len(hx):
        comps.append(Comparison("fma|harmonix", fma, hx, MEL, ref=ha, baseline=hb, kind="baseline", cnn=True,
                                groups=NO_GRID))  # tracker vs human grid
    if sanity:
        for v, base, pre in (("tracked~shuffle0", fma, ALL), ("tracked~loop4", fma, ALL),
                             ("human~shuffle0", hx, MEL), ("human~loop4", hx, MEL)):
            src_name = "fma" if base is fma else "harmonix"
            fake = select(rows, f"{src_name}~{v.split('~')[1]}", src_name, v)
            if len(fake):
                comps.append(Comparison(f"{fake.name}|{src_name}", fake, base, pre, kind="sanity", segments=False,
                                        groups=NO_GRID))  # transforms re-grid the track exactly
    return comps


# ── Running ──────────────────────────────────────────────────────────────────


def run_comparison(c: Comparison, genres: list[str], n_boot: int) -> dict:
    """Distances + discriminators per genre and pooled for one comparison."""
    out: dict = {"kind": c.kind, "prefixes": list(c.prefixes), "genres": {}}
    for g in genres:
        a, b = c.a.genre(g), c.b.genre(g)
        res: dict = {"n_a": len(a), "n_b": len(b)}
        if c.kind != "baseline" and len(a) >= 1 and len(b) >= 5:  # works for a single generated track
            res["profile"] = profile(a, b, c.space([a, b]))
        if len(a) < 3 or len(b) < 3:
            out["genres"][g] = res
            continue
        space = c.space([a, b])
        if c.ref is not None and c.baseline is not None:
            ref, base = c.ref.genre(g), c.baseline.genre(g)
            if len(ref) >= 3 and len(base) >= 3:
                dspace = c.space([a, ref, base])
                n = min(len(a), len(ref), len(base))
                emb = Embedding(ref, dspace, n) if len(ref) >= 9 and n >= 6 else None
                res["distances"] = compare(a, ref, dspace, n=n, emb=emb, n_boot=n_boot)
                res["baseline_distances"] = compare(base, ref, dspace, n=n, emb=emb, n_boot=n_boot)
        res["discrim"] = discriminate(a, b, space, genre=g)
        res["group_discrim"] = _group_discrim(c, a, b, space, g)
        if c.segments:
            res["segment_discrim"] = discriminate(a, b, c.space([a, b], True), segments=True, importance=False, genre=g)
        out["genres"][g] = res
    # Pooled over the requested genres (classes balanced per genre).
    a = Side(c.a.name, [r for r in c.a.rows if set(r.genres) & set(genres)])
    b = Side(c.b.name, [r for r in c.b.rows if set(r.genres) & set(genres)])
    space = c.space([a, b])
    out["pooled"] = {"n_a": len(a), "n_b": len(b), "discrim": discriminate(a, b, space),
                     "group_discrim": _group_discrim(c, a, b, space, None)}
    if c.segments:
        out["pooled"]["segment_discrim"] = discriminate(a, b, c.space([a, b], True), segments=True, importance=False)
    return out


# Modules whose source decides a comparison result (part of the comparison cache key).
_RESULT_MODULES = ("bench.py", "dataset.py", "discrim.py", "distances.py", "groups.py", "profile.py")


def _code_hash() -> str:
    """SHA-1 over the sources of the modules that compute comparison results."""
    h = hashlib.sha1()
    for name in _RESULT_MODULES:
        with open(os.path.join(os.path.dirname(__file__), name), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


def cached_comparison(c: Comparison, genres: list[str], n_boot: int, shas: dict[str, str], cache_dir: str) -> tuple[dict, bool]:
    """`run_comparison` behind a result cache (cache/comp/<key>.pkl). The key covers
    the tracks of every side (file hashes), the feature registry and the result
    code, so the real-vs-real baselines and the sanity fakes are computed once
    and re-used by every later run; a new generated set only pays for its own
    comparisons. Returns (result, was_cached)."""
    sides = [c.a, c.b] + [s for s in (c.ref, c.baseline) if s is not None]
    ident = [[s.name, sorted((r.key, r.variant, shas.get(r.key, "")) for r in s.rows)] for s in sides]
    key = hashlib.sha1(repr((c.name, c.prefixes, c.kind, c.segments, c.groups, genres, n_boot, registry_version(),
                             _code_hash(), ident)).encode()).hexdigest()
    path = os.path.join(cache_dir, "comp", f"{key}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh), True
    res = run_comparison(c, genres, n_boot)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        pickle.dump(res, fh, protocol=4)
    os.replace(tmp, path)
    return res, False


def _group_discrim(c: Comparison, a: Side, b: Side, space: dict, genre: str | None) -> dict:
    """Track-level discriminator accuracy per feature group (pattern vs production
    vs grid), so a total accuracy can be attributed."""
    out = {}
    for grp in c.groups:
        sub = restrict(space, (grp,))
        if sub:
            out[grp] = discriminate(a, b, sub, importance=False, genre=genre, n_null=8)
    return out


def _first_per_genre(refs: list, n: int) -> list:
    """The first n refs of each genre (input order)."""
    cnt: dict[str, int] = {}
    out = []
    for x in refs:
        if cnt.get(x.genre, 0) < n:
            cnt[x.genre] = cnt.get(x.genre, 0) + 1
            out.append(x)
    return out


def tracker_summary(refs, results) -> dict:
    """Mean beat / downbeat F-measure of the tracker on generated tracks per genre."""
    acc: dict[str, list] = {}
    for r in refs:
        res = results.get(r.key, {})
        e = res.get("variants", {}).get("tracked", {})
        if "tracker_acc" in e:
            acc.setdefault(f"{r.source}/{r.genre}", []).append(e["tracker_acc"])
    out = {}
    for k, v in sorted(acc.items()):
        out[k] = {m: float(np.nanmean([x.get(m, np.nan) for x in v])) for m in ("beat_f", "downbeat_f", "tempo_ratio")}
        out[k]["n"] = len(v)
        out[k]["octave_errors"] = int(sum(1 for x in v if abs(np.log2(x.get("tempo_ratio", 1.0))) > 0.3))
    return out


def run_benchmark(gen_dirs: list[str], real: list[str], genres: list[str], sanity: bool = False,
                  workers: int = 4, limit_gen: int | None = None, limit_real: int | None = None,
                  cnn: str | None = None, cnn_budget: float = 480.0, n_boot: int = 100,
                  cache_dir: str = CACHE_DIR, extract_only: bool = False,
                  fma_plausible: tuple[str, ...] = ("dnb",), findings_only: bool = False) -> dict:
    """Full benchmark; returns the report dict (see report.py for the layout)."""
    t0 = time.time()
    refs: list[src.TrackRef] = []
    gen_sets = []
    for d in gen_dirs:
        r = src.discover_gen(d)
        r = [x for x in r if x.genre in genres]
        if limit_gen:
            r = _first_per_genre(r, limit_gen)
        refs += r
        gen_sets.append(os.path.basename(os.path.normpath(d)))
    if sanity:
        make_click_set(CLICK_DIR, per_genre=10, dur=120.0, genres=tuple(genres))
        refs += [x for x in src.discover_gen(CLICK_DIR) if x.genre in genres]
    transforms: dict[str, tuple[str, ...]] = {}
    if "fma" in real:
        # Genres in `fma_plausible` keep only tracks with a plausible tempo flag (dnb label noise).
        fr = [x for x in src.discover_fma(limit_per_genre=limit_real, plausible_only=fma_plausible) if x.genre in genres]
        refs += fr
        if sanity:
            transforms.update({x.key: ("shuffle0", "loop4") for x in fr})
    if "harmonix" in real:
        hr = [x for x in src.discover_harmonix(limit_per_genre=limit_real) if set(x.genres()) & set(genres)]
        refs += hr
        if sanity:
            transforms.update({x.key: ("shuffle0", "loop4") for x in hr})
    if "local" in real:
        refs += src.discover_local()
    print(f"[bench] {len(refs)} tracks: " + ", ".join(f"{s}={sum(1 for r in refs if r.source == s)}" for s in sorted({r.source for r in refs})), flush=True)
    results = extract_all(refs, workers=workers, cache_dir=cache_dir, transforms=transforms)
    t_extract = time.time() - t0
    secs = [r["seconds"] for r in results.values() if "seconds" in r and r["seconds"] > 1.0]
    report: dict = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "genres": genres, "gen_sets": gen_sets, "real": real,
        "n_tracks": {s: sum(1 for r in refs if r.source == s) for s in sorted({r.source for r in refs})},
        "fma_plausible_only": list(fma_plausible),
        "n_fma_per_genre": {g: sum(1 for r in refs if r.source == "fma" and r.genre == g) for g in genres},
        "errors": [{"key": r["key"], "error": r["error"]} for r in results.values() if "error" in r],
        "timing": {"extract_s": round(t_extract, 1), "uncached_tracks": len(secs),
                   "uncached_s_per_track_median": float(np.median(secs)) if secs else None},
        "tracker": tracker_summary(refs, results),
    }
    if extract_only:
        return report
    rows = build_rows(refs, results)
    # Ranked give-aways with real-vs-real floors (works from one generated track per genre).
    hx_sources = src.harmonix_form_sources(refs)  # forms copied from Harmonix songs: not independent
    report["harmonix_form_sources"] = sorted(hx_sources)
    report["findings"] = {s: build_findings(rows, s, genres, hx_sources, src.harmonix_form_genres(refs)) for s in gen_sets}
    print(f"[bench] findings: {time.time() - t0 - t_extract:.0f}s", flush=True)
    if findings_only:
        return report
    comps = build_comparisons(rows, gen_sets, sanity, hx_sources)
    shas = {k: r.get("sha", "") for k, r in results.items()}
    report["comparisons"] = {}
    for c in comps:
        tc = time.time()
        report["comparisons"][c.name], hit = cached_comparison(c, genres, n_boot, shas, cache_dir)
        print(f"[bench] {c.name}: {time.time() - tc:.0f}s{' (cached)' if hit else ''}", flush=True)
    if cnn:
        from gen.realism.cnn import run_cnn

        report["cnn"] = {}
        for c in comps:
            if c.cnn:
                a = Side(c.a.name, [r for r in c.a.rows if set(r.genres) & set(genres)])
                b = Side(c.b.name, [r for r in c.b.rows if set(r.genres) & set(genres)])
                print(f"[bench] cnn {c.name} ...", flush=True)
                report["cnn"][c.name] = run_cnn(a, b, device=cnn, budget_s=cnn_budget)
    report["timing"]["total_s"] = round(time.time() - t0, 1)
    return report

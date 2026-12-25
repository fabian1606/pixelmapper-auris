"""report.json -> report.md, and the before/after comparison of two tags."""

from __future__ import annotations

import json
import math
import os

import numpy as np

# ── Helpers ──────────────────────────────────────────────────────────────────


def _f(x, nd: int = 2) -> str:
    """Formats a number (or '-')."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    return f"{x:.{nd}f}"


def _acc(d: dict | None) -> float | None:
    """Best held-out balanced accuracy of a discriminator result."""
    return None if not d or "best_accuracy" not in d else d["best_accuracy"]


def _accs(d: dict | None) -> str:
    """Accuracy with a '*' when it exceeds the 95th percentile of chance."""
    a = _acc(d)
    if a is None:
        return "-"
    p95 = (d.get("null") or {}).get("p95")
    return f"{a:.2f}" + ("*" if p95 is not None and a > p95 else "")


def _ratio(res: dict) -> float | None:
    """Frechet distance ratio comparison / real-vs-real baseline."""
    try:
        return res["distances"]["frechet"]["mean"] / max(res["baseline_distances"]["frechet"]["mean"], 1e-9)
    except (KeyError, TypeError):
        return None


def feature_ratios(res: dict) -> list[tuple[str, dict, dict, float]]:
    """(feature, dist, baseline, ratio) sorted by ratio (largest gap first)."""
    d = res.get("distances", {}).get("features", {})
    b = res.get("baseline_distances", {}).get("features", {})
    out = []
    for k, v in d.items():
        if k in b and v.get("mean") is not None and b[k].get("mean") is not None:
            out.append((k, v, b[k], v["mean"] / max(b[k]["mean"], 1e-3 if v["kind"] == "js" else 0.05)))
    return sorted(out, key=lambda t: -t[3])


# ── Markdown ─────────────────────────────────────────────────────────────────


def to_markdown(rep: dict, tag: str) -> str:
    """Human-readable report (see README "How to read the report")."""
    L = [f"# Realism benchmark: {tag}", "", f"created {rep['created']} | genres {', '.join(rep['genres'])} | "
         f"generated sets {', '.join(rep['gen_sets']) or '-'} | real {', '.join(rep['real'])}", ""]
    L.append("Tracks: " + ", ".join(f"{k} {v}" for k, v in rep["n_tracks"].items()))
    if rep.get("n_fma_per_genre"):
        L.append("FMA per genre: " + ", ".join(f"{k} {v}" for k, v in rep["n_fma_per_genre"].items())
                 + f" (tempo-plausible tracks only for: {', '.join(rep.get('fma_plausible_only') or []) or '-'})")
    t = rep["timing"]
    L.append(f"Timing: extraction {t.get('extract_s')} s ({t.get('uncached_tracks')} uncached tracks, median "
             f"{_f(t.get('uncached_s_per_track_median'), 1)} s each), total {t.get('total_s')} s")
    if rep.get("errors"):
        L.append(f"**{len(rep['errors'])} tracks failed** (see report.json `errors`).")
    L += ["", "Reading guide: discriminator accuracy 0.50 = indistinguishable, 1.00 = always detected; '*' = above the "
          "95th percentile of chance (labels permuted between groups), i.e. significant. "
          "Distance ratio = distance(comparison) / distance(real-vs-real baseline) at equal sample size; ~1 = as close "
          "as two real samples, > 2 = clear gap. Give-aways rank statistics by the cross-validated AUC of a classifier "
          "on that statistic alone, with the direction of side A (first name) relative to side B.", ""]
    for s in rep.get("findings") or {}:
        L += [f"Ranked give-aways with real-vs-real floors: `findings_{s}.md` (same folder).", ""]
    comps = rep.get("comparisons", {})
    genres = rep["genres"]
    # Summary table.
    L += ["## Summary (best track-level discriminator accuracy / segment accuracy / Frechet ratio)", ""]
    L.append("| comparison | " + " | ".join(genres) + " | pooled |")
    L.append("|---" * (len(genres) + 2) + "|")
    order = sorted(comps, key=lambda k: ({"gen": 0, "baseline": 1, "sanity": 2}[comps[k]["kind"]], k))
    for name in order:
        c = comps[name]
        cells = []
        for g in genres:
            r = c["genres"].get(g, {})
            if "discrim" not in r:
                cells.append(f"n={r.get('n_a', 0)}/{r.get('n_b', 0)}")
                continue
            cells.append(f"{_accs(r['discrim'])} / {_accs(r.get('segment_discrim'))} / {_f(_ratio(r), 1)}")
        p = c["pooled"]
        cells.append(f"{_accs(p['discrim'])} / {_accs(p.get('segment_discrim'))}")
        L.append(f"| {name} ({c['kind']}) | " + " | ".join(cells) + " |")
    # Per feature group.
    L += ["", "## Track-level accuracy by feature group (pattern / production / grid; see groups.py)", "",
          "| comparison | " + " | ".join(genres) + " | pooled |", "|---" * (len(genres) + 2) + "|"]
    for name in order:
        c = comps[name]
        cells = []
        for r in [c["genres"].get(g, {}) for g in genres] + [c["pooled"]]:
            gd = r.get("group_discrim") or {}
            cells.append(" / ".join(_accs(gd.get(k)) for k in ("pattern", "production", "grid") if k in gd) or "-")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    # Tracker sanity.
    if rep.get("tracker"):
        L += ["", "## Beat tracker vs ground truth on generated tracks", "",
              "| set/genre | n | beat F | downbeat F | tempo ratio | octave errors |", "|---|---|---|---|---|---|"]
        for k, v in rep["tracker"].items():
            L.append(f"| {k} | {v['n']} | {_f(v['beat_f'], 3)} | {_f(v['downbeat_f'], 3)} | {_f(v['tempo_ratio'], 3)} | {v['octave_errors']} |")
    # CNN.
    if rep.get("cnn"):
        L += ["", "## CNN on beat-synchronous mel patches (held-out balanced accuracy)", "",
              "| comparison | patch acc | track acc | per genre | device | epochs | s |", "|---|---|---|---|---|---|---|"]
        for k, v in rep["cnn"].items():
            if "skipped" in v:
                L.append(f"| {k} | skipped: {v['skipped']} | | | | | |")
                continue
            pg = ", ".join(f"{g} {_f(a)}" for g, a in v.get("per_genre_patch_acc", {}).items())
            L.append(f"| {k} | {_f(v['val_patch_acc'])} | {_f(v['val_track_acc'])} | {pg} | {v['device']} | {v['epochs']} | {v['seconds']} |")
    # Details.
    for name in order:
        c = comps[name]
        L += ["", f"## {name} ({c['kind']}; features {'+'.join(c['prefixes'])})"]
        blocks = [(g, c["genres"].get(g, {})) for g in genres] + [("pooled", c["pooled"])]
        for g, r in blocks:
            if "discrim" not in r and "profile" not in r:
                continue
            L += ["", f"### {name} / {g}  (n = {r.get('n_a')} vs {r.get('n_b')})", ""]
            if "profile" in r:
                L += _profile_md(r["profile"])
            if "discrim" not in r:
                continue
            d = r["discrim"]
            if "skipped" in d:
                L.append(f"discriminator skipped: {d['skipped']}")
            else:
                ms = d["models"]
                L.append("discriminator (track): " + ", ".join(
                    f"{m} acc {_f(v['balanced_accuracy'])} AUC {_f(v['auc'])}" for m, v in ms.items())
                    + f" ({d['n_per_class']} per class, {d.get('n_groups', '?')} groups, {d['folds']} folds; "
                    f"chance level with permuted labels: mean {_f((d.get('null') or {}).get('mean'))}, "
                    f"95th pct {_f((d.get('null') or {}).get('p95'))})")
            sd = r.get("segment_discrim")
            if sd and "models" in sd:
                L.append("discriminator (16-bar segments): " + ", ".join(
                    f"{m} acc {_f(v['balanced_accuracy'])}" for m, v in sd["models"].items())
                    + f" (chance 95th pct {_f((sd.get('null') or {}).get('p95'))})")
            if d.get("giveaways") and not name.endswith("_b"):  # not for real-vs-real splits
                L += ["", "| # | give-away feature | AUC alone | perm. importance | side A vs B |", "|---|---|---|---|---|"]
                for i, gw in enumerate(d["giveaways"][:10]):
                    L.append(f"| {i + 1} | `{gw['feature']}` | {_f(gw['single_auc'])} | {_f(gw['perm_importance'], 3)} | {gw['direction']} |")
            fr = feature_ratios(r)
            if fr:
                fd = r["distances"].get("frechet", {})
                fb = r["baseline_distances"].get("frechet", {})
                L += ["", f"Frechet: {_f(fd.get('mean'))} [{_f(fd.get('lo'))}, {_f(fd.get('hi'))}] vs real-vs-real "
                      f"{_f(fb.get('mean'))} [{_f(fb.get('lo'))}, {_f(fb.get('hi'))}] (n = {r['distances']['n']} per side)", "",
                      "| feature | metric | distance [95% CI] | real-vs-real | ratio | A median | ref median |", "|---|---|---|---|---|---|---|"]
                for k, v, b, q in fr[:15]:
                    med = (f"{_f(v.get('median_a'), 3)} | {_f(v.get('median_ref'), 3)}" if v["kind"] == "w1" else "| ")
                    L.append(f"| `{k}` | {v['kind']} | {_f(v['mean'], 3)} [{_f(v['lo'], 3)}, {_f(v['hi'], 3)}] | "
                             f"{_f(b['mean'], 3)} | {_f(q, 1)} | {med} |")
    return "\n".join(L) + "\n"


def _profile_md(pr: dict, max_tracks: int = 3) -> list[str]:
    """Markdown of a per-track outlier profile (genre summary + a few tracks)."""
    L = [f"Track profile vs {pr['n_ref']} real tracks (percentile inside the real distribution; hist = "
         "percentile of the JS distance to the real mean shape):", "",
         "| statistic | median percentile of generated tracks | outlier |", "|---|---|---|"]
    for it in pr["summary"][:12]:
        L.append(f"| `{it['feature']}` | {it['median_percentile']:.2f} | {'**yes**' if it['outlier'] else ''} |")
    for key, items in list(pr["tracks"].items())[:max_tracks]:
        L += ["", f"Most atypical statistics of `{key}`:", "", "| statistic | percentile | robust z | detail |", "|---|---|---|---|"]
        for it in items[:10]:
            L.append(f"| `{it['feature']}` | {it['percentile']:.2f} | {it['z']:+.1f} | {it['desc']} |")
    return L + [""]


# ── Before / after ───────────────────────────────────────────────────────────


def compare_reports(a: dict, b: dict, tag_a: str, tag_b: str) -> str:
    """Markdown table of the changes between two reports (A = before, B = after)."""
    L = [f"# Realism benchmark: {tag_a} -> {tag_b}", "",
         "Accuracy closer to 0.50 and distance ratio closer to 1 = more realistic.", "",
         "| comparison | genre | acc A | acc B | seg acc A | seg acc B | Frechet ratio A | Frechet ratio B |",
         "|---|---|---|---|---|---|---|---|"]
    ca, cb = a.get("comparisons", {}), b.get("comparisons", {})
    moved = []
    for name in sorted(set(ca) | set(cb)):
        for g in list(a.get("genres", [])) + ["pooled"]:
            ra = ca.get(name, {}).get("genres", {}).get(g) if g != "pooled" else ca.get(name, {}).get("pooled")
            rb = cb.get(name, {}).get("genres", {}).get(g) if g != "pooled" else cb.get(name, {}).get("pooled")
            ra, rb = ra or {}, rb or {}
            if "discrim" not in ra and "discrim" not in rb:
                continue
            L.append(f"| {name} | {g} | {_f(_acc(ra.get('discrim')))} | {_f(_acc(rb.get('discrim')))} | "
                     f"{_f(_acc(ra.get('segment_discrim')))} | {_f(_acc(rb.get('segment_discrim')))} | "
                     f"{_f(_ratio(ra), 1)} | {_f(_ratio(rb), 1)} |")
            fa = {k: q for k, _, _, q in feature_ratios(ra)}
            fb = {k: q for k, _, _, q in feature_ratios(rb)}
            for k in set(fa) & set(fb):
                moved.append((name, g, k, fa[k], fb[k]))
    if moved:
        moved.sort(key=lambda t: -abs(np.log((t[4] + 1e-3) / (t[3] + 1e-3))))
        L += ["", "## Feature distance ratios that moved most", "", "| comparison | genre | feature | ratio A | ratio B |", "|---|---|---|---|---|"]
        for name, g, k, x, y in moved[:30]:
            L.append(f"| {name} | {g} | `{k}` | {_f(x, 1)} | {_f(y, 1)} |")
    return "\n".join(L) + "\n"


def write(report: dict, out_dir: str, tag: str) -> None:
    """Writes report.json + report.md atomically."""
    from gen.realism.findings_md import to_markdown as findings_markdown

    os.makedirs(out_dir, exist_ok=True)
    files = [("report.json", json.dumps(report, indent=1, default=_json_default)), ("report.md", to_markdown(report, tag))]
    if "comparisons" not in report:  # --findings-only / --extract-only: keep an existing full report
        files = [("findings.json", files[0][1])]
    files += [(f"findings_{s}.md", findings_markdown(fd, tag, s)) for s, fd in (report.get("findings") or {}).items() if fd]
    for name, text in files:
        tmp = os.path.join(out_dir, name + ".tmp")
        with open(tmp, "w") as fh:
            fh.write(text)
        os.replace(tmp, os.path.join(out_dir, name))


def _json_default(o):
    """numpy -> JSON."""
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))

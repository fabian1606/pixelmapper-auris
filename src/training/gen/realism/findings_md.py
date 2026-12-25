"""findings dict (findings.build) -> findings.md: the to-do list for the
composition (pattern statistics) and renderer / mix (production statistics)
workstreams, every number next to its real-vs-real floor."""

from __future__ import annotations

# Plain-word meaning of a statistic, looked up by key prefix (longest match wins).
MEANING = {
    "m.tempo.bpm": "tempo", "m.tempo.drift": "bar-to-bar tempo variation", "m.tempo.jitter": "beat-to-beat irregularity",
    "m.pos16.": "where in the bar the energy of that frequency band falls", "a.pos16.": "where in the bar the onsets of that frequency band fall",
    "m.pos12.": "where in the bar the energy of that frequency band falls", "a.pos12.": "where in the bar the onsets of that frequency band fall",
    "m.sync.": "syncopation of that frequency band", "a.sync.": "syncopation of the onsets of that frequency band",
    "m.var.bar_change": "share of bars that differ from the previous bar", "a.var.bar_change": "share of bars that differ from the previous bar",
    "m.var.hamming": "how much consecutive bars differ", "a.var.hamming": "how much consecutive bars differ",
    "m.ssim.copies": "share of bars that are near-exact copies of an earlier bar", "a.ssim.copies": "share of bars that are near-exact copies of an earlier bar",
    "m.ssim.lag": "similarity of bars N bars apart", "a.ssim.lag": "similarity of bars N bars apart",
    "m.rep.spec": "repetition spectrum over lags 1..32 bars", "m.rep.peak_lag": "strongest repetition lag",
    "m.rep.pow2_contrast": "extra similarity at 4/8/16/32 bars",
    "m.nov.peak_rate": "section boundaries per 32 bars", "m.nov.height_mean": "strength of section boundaries",
    "m.nov.height_cv": "how uneven the boundary strengths are", "m.nov.contrast": "sharpness of section boundaries",
    "m.sec.len_med": "median section length (bars)", "m.sec.len": "section length distribution",
    "m.sec.mult4": "share of sections that are multiples of 4 bars", "m.sec.mult8": "share of sections that are multiples of 8 bars",
    "m.layers.hist": "number of active frequency layers per bar", "m.layers.mean": "mean share of active layers",
    "m.layers.change_mod4": "layer changes aligned to 4-bar boundaries", "m.layers.change": "how often the number of layers changes",
    "m.layers.run_med": "bars between layer changes",
    "m.loud.range": "level range over the track", "m.loud.std": "level variation between bars",
    "m.loud.diff_std": "bar-to-bar level jumps", "m.loud.drops": "level drops > 6 dB per 32 bars",
    "m.loud.ac8": "8-bar periodicity of the level", "m.loud.dec": "level in that tenth of the track (dB re median)",
    "a.chord.per_bar": "harmony changes per bar", "a.chord.dist_mean": "size of harmony changes",
    "a.chord.db_ratio": "harmony changes on the bar line vs inside the bar",
    "a.density.bar_cv": "bar-to-bar variation of the onset count", "a.density.": "onsets per beat in that frequency band",
    "a.accent.": "spread of onset strengths (velocity / accents)",
    "a.mt.spread.": "micro-timing spread of that frequency band's onsets (ms)", "a.mt.hist": "distribution of onset deviations from the grid",
    "a.mt.swing": "swing (odd vs even 16ths)",
}
GROUP_TITLE = {
    "pattern": "PATTERN give-aways (composition: notes, rhythm, structure, timing)",
    "production": "PRODUCTION give-aways (renderer / mix: levels, layers, accents)",
    "grid": "GRID statistics (tempo curve of the beat grid)",
}


def meaning(key: str) -> str:
    """Plain-word meaning of a statistic key."""
    hit = max((p for p in MEANING if key.startswith(p)), key=len, default=None)
    return MEANING[hit] if hit else ""


def _g(x: float) -> str:
    """Compact number."""
    return f"{x:.3g}"


def _strength(f: dict, n_gen: int, auc_fw: float) -> str:
    """Evidence label of one statistic."""
    if n_gen >= 3 and f["auc"] > auc_fw:
        return "solid"
    if n_gen >= 3 and f["auc"] > f["auc_floor"]:
        return "likely"
    return ""


def genre_table(gf: dict, group: str, top: int) -> list[str]:
    """Ranked table of one feature group of one genre."""
    feats = [f for f in gf["features"] if f["group"] == group]
    n = gf["n_gen"]
    # Rank: beyond the real band first, then by evidence (AUC for sets, tail share for single tracks).
    feats.sort(key=lambda f: (-(f["auc"] - f["auc_floor"]) if n >= 3 else f["tail"], -abs(f["z"]) / max(f["z95"], 1e-6)))
    shown = [f for f in feats if (f["outside"] >= 0.5 if n < 3 else f["auc"] > f["auc_floor"])][:top]
    L = [f"**{GROUP_TITLE[group]}** — {len(shown)} of {len(feats)} statistics listed", ""]
    if not shown:
        return L + ["none outside the real range.", ""]
    single = n < 3  # AUCs of one or two tracks only repeat the tail share: leave them out
    L += ["| # | statistic | meaning | generated | real median [5 %, 95 %] | effect z | floor: real 95 % of abs(z) | real tracks as extreme |"
          + ("" if single else " AUC | floor AUC | evidence |"), "|---" * (8 if single else 11) + "|"]
    for i, f in enumerate(shown):
        gen = _g(f["gen"]) if f["kind"] == "scalar" else f"shape distance {_g(f['gen'])}; {f.get('shape', '')}"
        L.append(f"| {i + 1} | `{f['feature']}` | {meaning(f['feature'])} | {gen} | {_g(f['real_med'])} [{_g(f['real_lo'])}, {_g(f['real_hi'])}] | "
                 f"{f['z']:+.1f} | {f['z95']:.1f} | {f['tail']:.0%} |"
                 + ("" if single else f" {f['auc']:.2f} | {f['auc_floor']:.2f} | {_strength(f, n, gf['auc_fw'])} |"))
    return L + [""]


def outlier_lines(gf: dict) -> list[str]:
    """Per-track outlier shares against the same share of the real tracks."""
    L = ["| group | statistics | generated: share outside the real 5-95 % band | real tracks: median / 95 % / max | real tracks with at least that share |",
         "|---|---|---|---|---|"]
    for grp, c in gf["outliers"].items():
        gen = ", ".join(f"{x:.0%}" for x in c["gen"][:6]) + (f" … (median {c['gen_median']:.0%}, n={len(c['gen'])})" if len(c["gen"]) > 6 else "")
        ps = sorted(c["p"])
        p = f"{ps[len(ps) // 2]:.1%}" + (" (median)" if len(ps) > 1 else "")
        L.append(f"| {grp} | {c['n_features']} | {gen} | {c['real_median']:.0%} / {c['real_p95']:.0%} / {c['real_max']:.0%} | {p} |")
    return L + [""]


def to_markdown(fd: dict, tag: str, set_name: str, top: int = 12) -> str:
    """Whole findings document of one generated set."""
    L = [f"# Findings: generated set `{set_name}` (benchmark tag {tag})", "",
         "How to read: every row places the generated tracks of a genre inside the real distribution of that genre. "
         "`effect z` = (generated median − real median) / real robust SD (for shapes: the same for the distance to the "
         "real mean shape). The floor columns say what real music reaches against the same reference: 95 % of the real "
         "tracks stay below `floor abs(z)`; `real tracks as extreme` is the share of real tracks at least as far out "
         "(cannot go below 1/(n+1)); `floor AUC` is the 95th percentile of the AUC that a random REAL sample of the same "
         "size reaches. Evidence `solid` = AUC above the family-wise floor (95th percentile of the best of all "
         "statistics for a real sample), `likely` = above the per-statistic floor only (expect ~5 % false alarms). With "
         "fewer than 3 generated tracks per genre there is no AUC: a row then only says that this one track lies "
         "outside the real 5-95 % band, which ~10 % of the statistics of a REAL track do as well - the per-genre "
         "outlier-share table and the all-genres table are the tests that count.", ""]
    for ref_name, part in fd.items():
        grid = ("generated and real both on beat_this grids, all statistics" if ref_name == "fma"
                else "generator ground-truth grid vs human grid, mel statistics only")
        L += [f"## Against {ref_name} ({grid})", ""]
        if part.get("form_excluded"):
            L += ["Generated song forms were copied from Harmonix songs (" + ", ".join(part["form_excluded"]) + "): these songs are "
                  "removed from the reference and the form / structure statistics (sections, novelty, repetition spectrum, "
                  "level contour, layer changes) are NOT compared against Harmonix in " + ", ".join(part.get("form_genres") or []) + ". Use the FMA part for them.", ""]
        pooled = [p for p in part["pooled"] if p["p_bonferroni"] < 0.05]
        hints = [p for p in part["pooled"] if p["p_bonferroni"] >= 0.05 and p["p"] < 0.01]
        L += [f"### All genres together ({part['pooled'][0]['n'] if part['pooled'] else 0} generated tracks; solid = Bonferroni p < 0.05 over {len(part['pooled'])} statistics)", "",
              "| statistic | group | meaning | mean percentile inside real (0.5 = typical) | per track | z | p (Bonferroni) |", "|---|---|---|---|---|---|---|"]
        for p in pooled + hints[:10]:
            per = " ".join(f"{x:.2f}" for x in p["pcts"]) if p.get("pcts") else f"n={p['n']}"
            L.append(f"| `{p['feature']}` | {p['group']} | {meaning(p['feature'])} | {p['mean_pct']:.2f} | {per} | {p['z']:+.1f} | "
                     f"{p['p_bonferroni']:.3g}{'' if p['p_bonferroni'] < 0.05 else ' (hint only)'} |")
        L.append("")
        if part.get("outlier_fisher"):
            L.append("Share of statistics outside the real band, all generated tracks combined (Fisher): "
                     + ", ".join(f"{grp} p = {v['p']:.2g} ({v['n']} tracks)" for grp, v in part["outlier_fisher"].items()) + ".")
            L.append("")
        for g, gf in part["genres"].items():
            L += [f"### {g} vs {ref_name} ({gf['n_gen']} generated, {gf['n_ref']} real" + (f"; family-wise AUC floor {gf['auc_fw']:.2f})" if gf["n_gen"] >= 3 else ")"), ""]
            L += outlier_lines(gf)
            for grp in ("pattern", "production", "grid"):
                if any(f["group"] == grp for f in gf["features"]):
                    L += genre_table(gf, grp, top)
    return "\n".join(L) + "\n"

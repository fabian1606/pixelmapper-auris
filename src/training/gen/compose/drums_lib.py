"""Hand-written drum pattern library per genre (all patterns written for this
project; breakbeats are "amen-/think-like" structures, not transcriptions).

Format: `LIB[style][role] = [(name, weight, bars), ...]` where `bars` is a list
of strings, one per bar (multi-bar patterns repeat with that period). Every
character is one grid step; the step length is bar_beats / len(string), so a
16-char 4/4 bar is a 16th grid, 12 chars in 3/4 or 6/8 are 16ths too.
    .  rest      x  normal hit      X  accented hit      g  ghost note
Styles are template drum styles (a genre can mix several, e.g. hiphop uses
"boombap" or "trap"). Meters other than 4/4 use the style suffix `_34`/`_68`.
"""

from __future__ import annotations

FOUR = "x...x...x...x..."

LIB: dict[str, dict[str, list[tuple[str, float, list[str]]]]] = {
    # ── House ────────────────────────────────────────────────────────────────
    "house": {
        "kick": [("4otf", 8, [FOUR]), ("4otf_push", 1, [FOUR, "x...x...x...x.x."]),
                 ("4otf_skip", 1, [FOUR, FOUR, FOUR, "x...x...x.....x."])],
        "clap": [("24", 8, ["....X.......X..."]), ("24_flam", 1, ["....X.......X..g"]),
                 ("24_late", 1, ["....X.......X.x."])],
        "snare": [("24", 3, ["....x.......x..."]), ("4", 1, ["............x..."])],
        "hat_closed": [("16_acc", 3, ["XgxgXgxgXgxgXgxg"]), ("off8", 2, ["..x...x...x...x."]),
                       ("8ths", 2, ["x.x.x.x.x.x.x.x."]), ("16_sparse", 1, ["x.xgx.xgx.xgx.xg"]),
                       ("gallop", 1, ["x.xxx.xxx.xxx.xx"])],
        "hat_open": [("off", 8, ["..x...x...x...x."]), ("off24", 1, ["......x.......x."]),
                     ("off_late", 1, ["..x...x...x...xx"])],
        "shaker": [("16", 3, ["gxgxgxgxgxgxgxgx"]), ("16_acc", 2, ["xgxXxgxXxgxXxgxX"]),
                   ("8off", 1, ["..x...x...x...x."])],
        "perc": [("conga1", 2, ["...x..x....x.x.."]), ("conga2", 2, ["x..x..x...x..x.."]),
                 ("bongo", 1, ["..xx..x...xx..x."]), ("clave", 1, ["x..x..x...x.x..."])],
        "rim": [("syn", 2, ["...x..x...x..x.."]), ("off", 1, ["..x.......x....."])],
        "ride": [("off", 2, ["..x...x...x...x."]), ("8", 1, ["x.x.x.x.x.x.x.x."])],
        "tambourine": [("off", 2, ["..x...x...x...x."]), ("16", 1, ["gxgxgxgxgxgxgxgx"])],
    },
    # ── Techno ───────────────────────────────────────────────────────────────
    "techno": {
        "kick": [("4otf", 10, [FOUR]), ("4otf_ghost", 2, ["x...x...x...x..g"]),
                 ("4otf_offkick", 1, ["x...x...x...x.x."])],
        "clap": [("24", 4, ["....x.......x..."]), ("4", 2, ["............x..."]),
                 ("off3", 1, ["..........x....."])],
        # (No 3-over-16 closed hat: as the only time-keeper it pulls a beat tracker to a dotted pulse;
        # in techno that figure belongs to percussion / rim under a straight hat.)
        "hat_closed": [("16", 3, ["xxXxxxXxxxXxxxXx"]), ("off8", 3, ["..x...x...x...x."]),
                       ("16_gate", 1, ["x.xxx.xxx.xxx.xx"]), ("8ths", 1, ["x.X.x.X.x.X.x.X."])],
        "hat_open": [("off", 8, ["..x...x...x...x."]), ("off_dbl", 1, ["..x...x...x...xx"])],
        "ride": [("off", 3, ["..x...x...x...x."]), ("16", 1, ["xgxgxgxgxgxgxgxg"])],
        "perc": [("3_16", 2, ["x..x..x..x..x..x"]), ("syn", 2, ["...x.....x...x.."]),
                 ("5_16", 1, ["x....x....x....x"]), ("metal", 1, [".x.....x.x.....x"])],
        "rim": [("3_16", 2, ["..x..x..x..x..x."]), ("syn", 1, ["...x..x....x..x."])],
        "shaker": [("16", 2, ["gxgxgxgxgxgxgxgx"])],
    },
    # ── Drum & bass ──────────────────────────────────────────────────────────
    "dnb": {
        "kick": [("twostep", 8, ["x.........x....."]), ("twostep_b", 4, ["x.........xx...."]),
                 ("twostep_c", 3, ["x.....x...x....."]), ("roller", 2, ["x.........x.....", "x.x.......x....."]),
                 ("amen_like", 2, ["x.x.......xx....", "..xx......x....."]),
                 ("think_like", 1, ["x.......x.x.....", "x..x....x.....x."])],
        "snare": [("24", 8, ["....X.......X..."]), ("24_ghost", 4, ["....X..g.g..X..g"]),
                  ("amen_like", 2, ["....X..g.g..X..g", ".g..X..g.g..X..."]),
                  ("think_like", 1, ["....X.......X..g", "....X..g....X.g."])],
        "hat_closed": [("8", 3, ["x.x.x.x.x.x.x.x."]), ("16_shuf", 3, ["xgxxxgxxxgxxxgxx"]),
                       ("off8", 2, ["..x...x...x...x."]), ("16", 1, ["xgxgxgxgxgxgxgxg"])],
        "ride": [("8", 3, ["x.x.x.x.x.x.x.x."]), ("off", 1, ["..x...x...x...x."])],
        "hat_open": [("off", 2, ["..x.......x....."]), ("4and", 1, ["..............x."])],
        "shaker": [("16", 1, ["gxgxgxgxgxgxgxgx"])],
        "perc": [("syn", 1, ["...x......x..x.."])],
    },
    # ── Drum & bass half-time feel ───────────────────────────────────────────
    "dnb_half": {
        "kick": [("half", 3, ["x.........x....."]), ("half_b", 1, ["x.....x........."])],
        "snare": [("3", 1, ["........X......."])],
        "hat_closed": [("8", 2, ["x.x.x.x.x.x.x.x."]), ("4", 1, ["x...x...x...x..."])],
    },
    # ── Hip-hop: boom bap ────────────────────────────────────────────────────
    "boombap": {
        "kick": [("bb1", 4, ["x......x.x......"]), ("bb2", 3, ["x.........x....."]),
                 ("bb3", 3, ["x..x......x..x.."]), ("bb4", 2, ["x.x.......x....x"]),
                 ("bb5", 2, ["x......x..x.....", "x......x.x....x."]), ("bb6", 1, ["x.....x.x...x..."]),
                 # Two-bar kicks with 16th doubles and ghost kicks (played-in MPC beats).
                 ("bb7", 2.5, ["x..x...x..x.....", "x......x.xx....."]), ("bb8", 2.5, ["x.....xx..x..x..", "x..x...x..x....."]),
                 ("bb9", 2, ["x......x.gx..g..", "x.x....x..x....."])],
        "snare": [("24", 5, ["....X.......X..."]), ("24_ghost", 2, ["....X.....g.X..."]),
                  ("24_late", 1, ["....X.......X..g"]), ("24_ghosts", 3, ["....X..g.g..X..g", "....X.g..g..X..."]),
                  ("24_drag", 1.5, ["....X.......X.gg"])],
        "hat_closed": [("8", 4, ["X.x.X.x.X.x.X.x."]), ("16", 3, ["xgxgxgxgxgxgxgxg"]),
                       ("8_open", 1, ["x.x.x.x.x.x.x..."]), ("4", 0.5, ["x...x...x...x..."]),
                       ("16_acc", 2.5, ["XgxgXgxgXgxgXgxg"]), ("8_skip", 2, ["X.x.X.xgX.x.X.xx"])],
        "hat_open": [("4and", 2, ["..............x."]), ("2and", 1, ["......x........."])],
        "rim": [("syn", 1, ["...x......x....."])],
        "shaker": [("16", 1, ["gxgxgxgxgxgxgxgx"])],
        "tambourine": [("24", 1, ["....x.......x..."])],
    },
    # ── Hip-hop: trap (half-time feel: snare on beat 3 at 130-165 BPM) ──────
    "trap": {
        "kick": [("t1", 3, ["x......x..x....."]), ("t2", 3, ["x.........x..x.."]),
                 ("t3", 2, ["x..x......x....x"]), ("t4", 2, ["x......x.x...x..", "x.........x....."]),
                 ("t5", 1, ["x.....x.........", "x.....x...x.x..."]),
                 ("t6", 2, ["x..x..x...x..x..", "x.....x..xx....."]), ("t7", 2, ["x.x....x..x.x...", "x......x.xx...x."])],
        "clap": [("3", 8, ["........X......."]), ("3_pre", 1, ["........X.....g."])],
        "snare": [("3", 4, ["........X......."]), ("3_ghost", 1, ["........X.g....."]), ("3_ghosts", 2, ["....g...X.....g."])],
        "hat_closed": [("8", 3, ["x.x.x.x.x.x.x.x."]), ("16", 3, ["xxxxxxxxxxxxxxxx"]),
                       ("8_16", 2, ["x.x.x.x.x.x.xxxx"]), ("16_acc", 1, ["Xxxxxx.xXxxxxx.x"]),
                       ("16_gap", 2, ["xxx.xxx.xxxxxx.x"])],
        "hat_open": [("4", 1, ["............x..."]), ("2and", 1, ["......x........."])],
        "perc": [("syn", 1, ["...x.....x......"])],
        "rim": [("syn", 1, ["......x.......x."])],
    },
    # ── Pop (programmed) ─────────────────────────────────────────────────────
    "pop": {
        "kick": [("rock", 4, ["x.......x.x....."]), ("4otf", 2, [FOUR]), ("syn", 2, ["x.....x...x....."]),
                 ("half", 1, ["x..........x...."]), ("pop2", 2, ["x.......x.......", "x.......x.x....x"]),
                 ("syn2", 2, ["x..x..x...x.....", "x..x..x...x..x.."]), ("pop3", 2, ["x.....x.x.....x.", "x.....x.x..x...."])],
        "snare": [("24", 8, ["....X.......X..."]), ("24_ghost", 1, ["....X..g....X..."])],
        "clap": [("24", 3, ["....x.......x..."]), ("3", 1, ["........x......."])],
        "hat_closed": [("8", 4, ["X.x.X.x.X.x.X.x."]), ("16", 2.5, ["XgxgXgxgXgxgXgxg"]),
                       ("off8", 1, ["..x...x...x...x."]), ("16_gh", 2, ["X.xgX.xgX.xgXgxg"])],
        "hat_open": [("4and", 2, ["..............x."]), ("off", 1, ["..x...x...x...x."])],
        "shaker": [("16", 2, ["gxgxgxgxgxgxgxgx"]), ("8", 1, ["x.x.x.x.x.x.x.x."])],
        "tambourine": [("24", 2, ["....x.......x..."]), ("8", 1, ["..x...x...x...x."])],
        "ride": [("8", 1, ["X.x.X.x.X.x.X.x."])],
        "perc": [("syn", 1, ["...x..x....x...."])],
    },
    # ── Band (written fallback; GMD performances are preferred) ─────────────
    "band": {
        "kick": [("rock", 5, ["x.......x.x....."]), ("rock2", 3, ["x.x.....x.x....."]),
                 ("drive", 2, ["x...x...x...x..."]), ("half", 1, ["x.........x....."]),
                 ("punk", 1, ["x.x.x.x.x.x.x.x."])],
        "snare": [("24", 8, ["....X.......X..."]), ("24_ghost", 2, ["....X..g....X..g"]),
                  ("half", 1, ["........X......."])],
        "hat_closed": [("8", 6, ["X.x.X.x.X.x.X.x."]), ("16", 2, ["XgxgXgxgXgxgXgxg"]),
                       ("4", 1, ["X...x...X...x..."])],
        "ride": [("8", 4, ["X.x.X.x.X.x.X.x."]), ("4", 1, ["X...X...X...X..."])],
        "hat_open": [("4and", 1, ["..............x."])],
        "tambourine": [("24", 1, ["....x.......x..."])],
    },
    # ── 3/4 and 6/8 (pop / band) ─────────────────────────────────────────────
    "pop_34": {
        "kick": [("waltz", 3, ["x..........."]), ("waltz2", 1, ["x.......x..."])],
        "snare": [("23", 3, ["....x...x..."]), ("3", 1, ["........X..."])],
        "hat_closed": [("8", 3, ["X.x.x.X.x.x."]), ("4", 1, ["x...x...x..."])],
        "ride": [("4", 1, ["X...x...x..."])],
        "shaker": [("16", 1, ["gxgxgxgxgxgx"])],
    },
    "pop_68": {
        "kick": [("68", 3, ["x..........."]), ("68b", 2, ["x.........x."]), ("68c", 1, ["x.....x....."])],
        "snare": [("4", 4, ["......X....."]), ("4_ghost", 1, ["......X...g."])],
        "hat_closed": [("8", 4, ["X.x.x.X.x.x."]), ("4", 1, ["X.....x....."])],
        "ride": [("8", 1, ["X.x.x.X.x.x."])],
        "tambourine": [("8", 1, ["x.x.x.x.x.x."])],
    },
}
LIB["band_34"] = LIB["pop_34"]
LIB["band_68"] = LIB["pop_68"]


def parse_bar(s: str, bar_beats: float) -> list[tuple[float, int]]:
    """Pattern string -> [(pos_beats, accent_class)] with 0 ghost, 1 normal, 2 accent."""
    step = bar_beats / len(s)
    out = []
    for i, c in enumerate(s):
        if c == ".":
            continue
        out.append((i * step, {"g": 0, "x": 1, "X": 2}[c]))
    return out

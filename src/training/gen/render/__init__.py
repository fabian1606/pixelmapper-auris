"""Renderer: Score -> stems, pre-master mix and mastered mix (workstream R).

Stable API
----------
`gen.render.presets.make_preset(role: str, style: str, rng: np.random.Generator) -> dict`
    JSON-serialisable concrete sound for a layer (engine name + all
    parameters + per-layer fx), randomised inside role/style; style is a genre
    key (house|techno|dnb|hiphop|pop|band; unknown -> pop). Opaque to the
    composition side, stored in `Layer.instrument["preset"]`.

`gen.render.mixer.render_score(score, library=None, progress=False) -> RenderResult`
    `RenderResult.stems`: {layer_id: float32 (n, 2)} with every per-layer
    effect (filter/automation, drive, EQ, chorus, delay, reverb send,
    sidechain, pan, level) rendered in; `premaster`: float32 (n, 2), exactly
    the sum of the stems (summed in float64, cast once); `mix`: float32 (n,2)
    after the master chain, peak <= ceiling (< 0 dBFS); `master_info`:
    applied master params, glue/limiter gain-reduction stats, LUFS;
    `layer_info`: per layer engine, preset name, render time, samples used,
    mix level (`level_mode` peak|loudness|hit, `level_db`, `dry_lufs`, `hit_db`, `hit_trim_db`,
    `kick_top_measured_db`, `kick_top_db` when a click was added).
    n = round(score.duration_s * score.sr). Deterministic from score.seed +
    layer ids (no global RNG). `library`: SampleLibrary, None (= lazily
    loaded per-process default from gen.sounds.library if available) or
    False (synthesis only).

Timing contract: each note's sound starts at sample round(note.t * sr) with
energy at that sample; delays are tempo-synced and quiet (presets_fx.py).

Modules
-------
dsp.py          shared DSP (band-limited oscillators, SVF, biquads, ...)
fx_kernels.py   compressor, delay, chorus, FDN reverb kernels (numba)
layer_fx.py     per-layer chain + automation + sidechain
levels.py       mix levels: peak-calibrated drums, loudness-balanced pitched layers, genre offsets,
                hit-level staging of kick / snare / clap, bass ring-out
kick_top.py     click layer for kicks without mid / high attack (beat stays visible above the sub band)
master.py       master chain (tonal balance, EQ, glue comp, soft clip, limiter, loudness)
tonal.py        spectral shape measure + gentle linear-phase EQ towards real music
loudness.py     approximate BS.1770 integrated loudness
checks.py       ear-less sanity checks of a render (clipping, loudness, DC, silent layers, stem sum)
mixer.py        render_score / RenderResult
presets*.py     preset randomisation per role family (+ fx defaults)
engines/        one module per instrument engine (interface: engines/base.py)
testing.py      hand-built test scores; demo.py writes listening examples
diag.py         real composer output: sample usage, speed, spectral shape vs Harmonix
diag_stems.py   same run + per-stem spectra and checks; tune_levels.py: what-if level fit
diag_beats.py   beat-tracker experiments: stored scores re-rendered with single changes, pulse measures
"""

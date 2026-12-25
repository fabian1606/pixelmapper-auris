/**
 * Review mode, tap-along: the user listens to a track and holds F while
 * tension is building (J: building strongly) and taps Space at the release.
 * Raw key events with the audio position are stored per take (review_tap.py);
 * his reaction lag is measured once per sitting with a short click calibration.
 * No model output is on screen.
 */

import { $, colour, post, RATE, type TapTrack } from './review_types';

/** Key -> stored key name. */
const KEYS: Record<string, 'build' | 'strong' | 'release'> = { f: 'build', j: 'strong', ' ': 'release' };
const CAL_CLICKS = 14;
const CAL_GAP_S = 0.62;
const LAG_KEY = 'pattern-review-lag';

interface KeyEvent { key: string; type: 'down' | 'up'; audio_t: number; perf_ms: number }
interface Lag { lag_ms: number; taps_ms: number[]; n: number; at: number }

export class TapRunner {
  index = 0;
  phase: 'calibrate' | 'ready' | 'playing' | 'finished' = 'ready';
  events: KeyEvent[] = [];
  saved = 0;
  lag: Lag | null = null;
  private active = false;
  private down = new Set<string>();
  private redoOf: string | null = null;
  private take = 1;
  private audio = $<HTMLAudioElement>('audio');
  private calClicks: number[] = [];
  private calTaps: number[] = [];
  private calCtx: AudioContext | null = null;

  constructor(public tracks: TapTrack[], private opts: { calibrate: boolean; block: number | null; session: string },
    private onProgress: (done: number) => void, private onDone: () => void) {
    try { this.lag = JSON.parse(sessionStorage.getItem(LAG_KEY) ?? 'null'); } catch { this.lag = null; }
  }

  start(): void {
    this.active = true;
    $('tap').hidden = false;
    $('tap-go').onclick = () => this.go();
    $('tap-redo').onclick = () => this.redo();
    if (this.opts.calibrate || !this.lag) this.showCalibration();
    else this.showTrack();
  }

  stop(): void {
    this.active = false;
    this.audio.pause();
    $('tap').hidden = true;
  }

  get track(): TapTrack | null {
    return this.tracks[this.index] ?? null;
  }

  // ── Calibration ───────────────────────────────────────────────────────────

  private showCalibration(): void {
    this.phase = 'calibrate';
    $('tap-track').textContent = 'Before the first track';
    $('tap-title').textContent = 'Tap Space on every click';
    $('tap-help').textContent = `${CAL_CLICKS} clicks follow. Tap Space exactly when you hear each one — this measures your reaction time, `
      + 'so your key presses can be placed correctly in the music.';
    $('tap-keys').hidden = true;
    $('tap-redo').hidden = true;
    $('tap-go').hidden = false;
    $('tap-status').textContent = '';
  }

  /** Plays the clicks (WebAudio, sample-accurate) and collects the taps. */
  private runCalibration(): void {
    const ctx = new AudioContext();
    this.calCtx = ctx;
    const t0 = ctx.currentTime + 0.8;
    this.calClicks = [];
    this.calTaps = [];
    for (let i = 0; i < CAL_CLICKS; i++) {
      const t = t0 + i * CAL_GAP_S;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.frequency.value = 1000;
      gain.gain.setValueAtTime(0.5, t);
      gain.gain.exponentialRampToValueAtTime(0.001, t + 0.05);
      osc.connect(gain).connect(ctx.destination);
      osc.start(t);
      osc.stop(t + 0.06);
      // What is heard lags the schedule by the output latency.
      this.calClicks.push(t + (ctx.outputLatency || 0));
    }
    $('tap-go').hidden = true;
    $('tap-status').textContent = 'Listen and tap…';
    window.setTimeout(() => this.finishCalibration(), (0.8 + CAL_CLICKS * CAL_GAP_S + 0.6) * 1000);
  }

  private finishCalibration(): void {
    const diffs: number[] = [];
    for (const tap of this.calTaps) {
      const near = this.calClicks.reduce((a, b) => (Math.abs(b - tap) < Math.abs(a - tap) ? b : a));
      if (Math.abs(tap - near) < 0.4) diffs.push((tap - near) * 1000);
    }
    void this.calCtx?.close();
    this.calCtx = null;
    if (diffs.length < 8) {
      $('tap-status').textContent = `Only ${diffs.length} taps were close to a click — please try once more.`;
      $('tap-go').hidden = false;
      return;
    }
    diffs.sort((a, b) => a - b);
    this.lag = { lag_ms: Math.round(diffs[Math.floor(diffs.length / 2)]), taps_ms: diffs.map((d) => Math.round(d)), n: diffs.length, at: Date.now() };
    try { sessionStorage.setItem(LAG_KEY, JSON.stringify(this.lag)); } catch { /* private mode */ }
    this.showTrack(`Your reaction time: ${this.lag.lag_ms} ms. `);
  }

  // ── Tracks ────────────────────────────────────────────────────────────────

  private showTrack(prefix = ''): void {
    const t = this.track!;
    this.phase = 'ready';
    this.events = [];
    this.down.clear();
    $('tap-keys').hidden = false;
    $('tap-track').textContent = `Track ${this.index + 1} of ${this.tracks.length} · ${t.genre === 'recording' ? 'one of your recordings' : t.genre}`;
    $('tap-title').textContent = 'Hold a key while tension is building';
    const len = Math.round(t.clip[1] - t.clip[0]);
    $('tap-help').textContent = `${prefix}${Math.floor(len / 60)}:${String(len % 60).padStart(2, '0')} of music. Hold F as long as you feel something is coming, `
      + 'J when it builds strongly, let go when it is over. Tap Space at the moment it releases. No key = nothing is building.';
    $('tap-go').hidden = false;
    $('tap-go').innerHTML = 'Start <kbd>Enter</kbd>';
    $('tap-redo').hidden = true;
    $('tap-status').textContent = '';
    if (!this.audio.src.endsWith(t.audio)) this.audio.src = t.audio;
    this.updateKeys();
  }

  /** Enter / the button: start the calibration, start the track, or keep the finished take. */
  go(): void {
    if (!this.active) return;
    if (this.phase === 'calibrate') this.runCalibration();
    else if (this.phase === 'ready') this.play();
    else if (this.phase === 'finished') void this.keep();
  }

  private play(): void {
    const t = this.track!;
    this.phase = 'playing';
    $('tap-go').hidden = true;
    $('tap-redo').hidden = false;
    $('tap-status').textContent = 'Playing…';
    const begin = (): void => {
      this.audio.playbackRate = RATE;
      this.audio.currentTime = t.clip[0];
      void this.audio.play().catch((e) => { $('error').textContent = `Audio cannot play: ${e.message}`; });
    };
    if (this.audio.readyState >= 1) begin();
    else this.audio.addEventListener('loadedmetadata', begin, { once: true });
  }

  /** R / the button: discard this take (it is still stored, marked incomplete) and start the track again. */
  redo(): void {
    if (!this.active || (this.phase !== 'playing' && this.phase !== 'finished')) return;
    this.audio.pause();
    void this.save(false).then((id) => {
      this.redoOf = id;
      this.take += 1;
      this.showTrack('Take discarded. ');
    });
  }

  private async keep(): Promise<void> {
    await this.save(true);
    this.saved += 1;
    this.redoOf = null;
    this.take = 1;
    this.index += 1;
    this.onProgress(this.index);
    if (this.index < this.tracks.length) this.showTrack();
    else { this.stop(); this.onDone(); }
  }

  /** Stores the take with its raw key events; returns the stored id. */
  private async save(complete: boolean): Promise<string | null> {
    const t = this.track!;
    try {
      const res = await post<{ id: string }>('/api/review/tap', {
        track: t.track, genre: t.genre, split: t.split, reason: t.reason, clip: t.clip, playback_rate: this.audio.playbackRate,
        take: this.take, redo_of: this.redoOf, block: this.opts.block, session: this.opts.session, lag_ms: this.lag?.lag_ms ?? null,
        lag_source: this.lag ? 'calibration' : null, calibration: this.lag ? { taps_ms: this.lag.taps_ms, n: this.lag.n } : null,
        events: this.events, complete,
      });
      return res.id;
    } catch (e) {
      $('error').textContent = `Take NOT saved: ${(e as Error).message}`;
      return null;
    }
  }

  // ── Keys and drawing ──────────────────────────────────────────────────────

  /** Key down / up; returns true when the key was used. */
  key(ev: KeyboardEvent, type: 'down' | 'up'): boolean {
    if (!this.active) return false;
    const k = ev.key.toLowerCase();
    if (this.phase === 'calibrate') {
      if (k === ' ' && type === 'down' && !ev.repeat && this.calCtx) { this.calTaps.push(this.calCtx.currentTime); return true; }
      if (k === 'enter' && type === 'down' && !this.calCtx) { this.go(); return true; }
      return k === ' ';
    }
    if (type === 'down' && k === 'enter') { this.go(); return true; }
    if (type === 'down' && k === 'r') { this.redo(); return true; }
    const name = KEYS[k];
    if (!name) return false;
    if (this.phase !== 'playing' || ev.repeat) return true;
    if (type === 'down' ? this.down.has(name) : !this.down.has(name)) return true;
    if (type === 'down') this.down.add(name); else this.down.delete(name);
    this.events.push({ key: name, type, audio_t: Math.round(this.audio.currentTime * 1000) / 1000, perf_ms: Math.round(performance.now() * 10) / 10 });
    this.updateKeys();
    return true;
  }

  private updateKeys(): void {
    document.querySelectorAll<HTMLElement>('#tap-keys .keycap').forEach((el) => el.classList.toggle('down', this.down.has(el.dataset.key!)));
  }

  /** Animation frame: ends the take at the end of the excerpt and draws his own holds (never the model). */
  frame(): void {
    if (!this.active || this.phase === 'calibrate') return;
    const t = this.track;
    if (!t) return;
    if (this.phase === 'playing' && (this.audio.currentTime >= t.clip[1] || this.audio.ended)) {
      this.audio.pause();
      // Keys still held end with the excerpt.
      for (const name of this.down) this.events.push({ key: name, type: 'up', audio_t: t.clip[1], perf_ms: Math.round(performance.now() * 10) / 10 });
      this.down.clear();
      this.updateKeys();
      this.phase = 'finished';
      $('tap-go').hidden = false;
      $('tap-go').innerHTML = 'Keep and continue <kbd>Enter</kbd>';
      $('tap-status').textContent = 'Finished. Keep this take, or redo the track if you were distracted.';
    }
    const canvas = $<HTMLCanvasElement>('tap-strip');
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = 90;
    if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    const ctx = canvas.getContext('2d')!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = colour('bg');
    ctx.fillRect(0, 0, w, h);
    const x = (s: number): number => ((s - t.clip[0]) / (t.clip[1] - t.clip[0])) * w;
    const now = this.phase === 'ready' ? t.clip[0] : this.audio.currentTime;
    const open: Record<string, number> = {};
    const band = (name: string, a: number, b: number): void => {
      ctx.fillStyle = colour('tension');
      ctx.globalAlpha = name === 'strong' ? 0.9 : 0.45;
      ctx.fillRect(x(a), name === 'strong' ? 10 : 40, Math.max(1, x(b) - x(a)), name === 'strong' ? 70 : 40);
      ctx.globalAlpha = 1;
    };
    for (const e of this.events) {
      if (e.key === 'release') {
        if (e.type === 'down') { ctx.fillStyle = colour('text'); ctx.fillRect(x(e.audio_t) - 1, 0, 3, h); }
      } else if (e.type === 'down') open[e.key] = e.audio_t;
      else if (open[e.key] !== undefined) { band(e.key, open[e.key], e.audio_t); delete open[e.key]; }
    }
    for (const [name, a] of Object.entries(open)) band(name, a, now);
    ctx.fillStyle = colour('text');
    ctx.fillRect(Math.round(x(now)), 0, 2, h);
  }
}

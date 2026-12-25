/**
 * Live page: analyses what is playing right now and draws it like an
 * oscilloscope — the sweep runs from left to right, jumps back to the start and
 * overwrites the previous sweep. Same lanes and markers as the listening check.
 */

import type { App } from './app';
import { BeatStrip } from './beat_strip';
import { BarTracker } from './bar_tracker';
import type { Beat } from './beats';
import { capture, type Capture } from './capture';
import { Controls } from './controls';
import { loadIndex } from './data';
import { drawLanes, GUTTER, readPalette, stackHeight, type Palette } from './lanes';
import { LiveStrip } from './live';
import { Scene } from './scene';
import { Timeline } from './timeline';
import type { Track, ViewIndex } from './types';

const $ = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;
const POLL_MS = 90;
const MAX_FRAMES = 21600; // about 17 minutes of history

/** Remembers a choice in this browser. */
const remember = (k: string, v: string): void => { try { localStorage.setItem(`pattern-live-${k}`, v); } catch { /* private mode */ } };
const recall = (k: string): string | null => { try { return localStorage.getItem(`pattern-live-${k}`); } catch { return null; } };

let index: ViewIndex;
let pal: Palette = {};
let app: App;
let controls: Controls;
let strip: LiveStrip;
let beatStrip: BeatStrip;
const tl = new Timeline();

/** Everything received so far: one growing row per channel. */
const history: Record<string, Uint8Array> = {};
let total = 0; // frames received since Start
let base = 0; // frame number of history[0]
let sweepFrames = 0;
let beats: Beat[] = [];
let tracker: BarTracker;

/** The running session. */
let id = '';
let cap: Capture | null = null;
let running = false;
let clockOffset = Infinity; // performance.now() / 1000 - audio time, the smallest seen
let lastSound = 0;
let flashed = 0;

// ── Sweep ───────────────────────────────────────────────────────────────────

/** Writes one history frame into the sweep. */
function plot(rows: Record<string, Uint8Array>, f: number): void {
  const i = f % sweepFrames;
  for (const ch of index.channels) rows[ch][i] = history[ch][f - base];
}

/** Clears a small gap ahead of the sweep, so new and old are told apart. */
function gap(rows: Record<string, Uint8Array>): void {
  const n = Math.max(6, Math.round(sweepFrames * 0.02));
  for (let k = 0; k < n; k++) {
    const i = (total + k) % sweepFrames;
    for (const ch of index.channels) rows[ch][i] = ch === 'state.silence' ? 255 : 0;
  }
}

/** Builds an empty sweep of the chosen length and fills in what is still known. */
function newSweep(): void {
  const seconds = Math.min(600, Math.max(5, Number($<HTMLInputElement>('sweep').value) || 30));
  sweepFrames = Math.round(seconds * index.fps);
  const rows: Record<string, Uint8Array> = {};
  for (const ch of index.channels) rows[ch] = new Uint8Array(sweepFrames).fill(ch === 'state.silence' ? 255 : 0);
  for (let f = Math.max(base, total - sweepFrames); f < total; f++) plot(rows, f);
  gap(rows);
  const track: Track = {
    meta: { id: 'live', title: 'Live', group: 'rec', genre: '', frames: sweepFrames, fps: index.fps, dur: seconds, audio: '', runs: [], marks: [], analyzer: null, truth: null, sections: null },
    rows, truth: null,
  };
  const scene = new Scene(track, index, controls?.thresholds ?? {}, controls?.visible);
  scene.externalBeats = true;
  app.scene = scene;
  tl.fit(seconds);
  placeBeats();
  controls?.apply();
}

/** Maps the counted beats onto the sweep. */
function placeBeats(): void {
  const s = app.scene;
  if (!s) return;
  const w = sweepFrames / index.fps;
  const now = total / index.fps;
  s.beats = beats.filter((b) => b.t > now - w * 0.98).map((b) => ({ ...b, t: b.t % w })).sort((a, b) => a.t - b.t);
}

/** Takes over new frames from the server. */
function append(bytes: Uint8Array, frames: number): void {
  if (!frames || !app.scene) return;
  if (total - base + frames > MAX_FRAMES) { // drop the oldest third
    const cut = Math.floor(MAX_FRAMES / 3);
    for (const ch of index.channels) history[ch].copyWithin(0, cut);
    base += cut;
  }
  index.channels.forEach((ch, c) => history[ch].set(bytes.subarray(c * frames, (c + 1) * frames), total - base));
  for (let f = total; f < total + frames; f++) plot(app.scene.track.rows, f);
  total += frames;
  gap(app.scene.track.rows);
  // The tracker carries tempo and bar on; only the new frames are added.
  for (let f = total - frames; f < total; f++) {
    const b = tracker.push(history.beat[f - base] / 255, history.downbeat[f - base] / 255);
    if (b) beats.push(b);
  }
  if (beats.length > 4000) beats = beats.slice(-3000);
  placeBeats();
  controls.apply(); // re-decodes and redraws
  // Flash tiles for events that are complete now (a peak needs its right neighbour).
  const at = total - 2;
  if (at % sweepFrames < flashed % sweepFrames) strip.reset(0);
  strip.frame((at % sweepFrames) / index.fps);
  flashed = at;
}

// ── Drawing ─────────────────────────────────────────────────────────────────

/** Sizes a canvas for the display and returns its context. */
function prepare(canvas: HTMLCanvasElement, h: number): [CanvasRenderingContext2D, number] {
  const dpr = devicePixelRatio || 1;
  const w = canvas.clientWidth;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.height = `${h}px`;
  }
  const ctx = canvas.getContext('2d')!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return [ctx, w];
}

function redraw(): void {
  if (!app.scene) return;
  const h = stackHeight(app.scene);
  const [ctx, w] = prepare($('lanes'), h);
  tl.x0 = GUTTER;
  tl.x1 = w - 8;
  drawLanes(ctx, w, app.scene, tl, pal);
}

/** Every animation frame: sweep line and beat display. */
function tick(): void {
  if (app.scene) {
    const h = stackHeight(app.scene);
    const [ctx, w] = prepare($('cursor'), h);
    ctx.clearRect(0, 0, w, h);
    if (total) {
      ctx.fillStyle = pal.playhead;
      ctx.fillRect(Math.round(tl.x((total % sweepFrames) / index.fps)) - 1, 14, 2, h - 14);
    }
    // The beat display counts on between updates, so it lights with the music and not with the network.
    const now = running && clockOffset < Infinity ? performance.now() / 1000 - clockOffset : total / index.fps;
    beatStrip.show(beats, now);
  }
  requestAnimationFrame(tick);
}

// ── Session ─────────────────────────────────────────────────────────────────

/** Calls the live API. */
async function api(action: string, query: Record<string, string | number>, body?: BodyInit): Promise<any> {
  const res = await fetch(`/api/live/${action}?${new URLSearchParams(query as Record<string, string>)}`, { method: 'POST', body });
  const out = await res.json();
  if (!res.ok) throw new Error(out.error ?? `HTTP ${res.status}`);
  return out;
}

const fail = (e: unknown): void => { $('error').textContent = (e as Error).message ?? String(e); };

async function start(): Promise<void> {
  $('error').textContent = '';
  const source = $<HTMLSelectElement>('source').value;
  remember('source', source);
  $('status').textContent = source === 'system' ? 'Starting… macOS may ask for permission.' : 'Starting…';
  try {
    let pending: Promise<unknown> = Promise.resolve();
    let ready = false;
    if (source !== 'system') {
      cap = await capture(source === 'default' ? '' : source, (x) => {
        // One after the other, so blocks never overtake each other.
        if (ready) pending = pending.then(() => api('push', { id }, x.buffer as ArrayBuffer)).catch(() => undefined);
      }, () => void stop());
      await listSources();
    }
    const s = await api('start', { run: app.run, source: source === 'system' ? 'system' : 'browser', rate: cap?.rate ?? 48000 });
    id = s.id;
    total = base = flashed = 0;
    beats = [];
    tracker = new BarTracker(index.fps);
    clockOffset = Infinity;
    lastSound = performance.now();
    for (const ch of index.channels) history[ch] = new Uint8Array(MAX_FRAMES + 2000);
    newSweep();
    running = ready = true;
    $('go').textContent = 'Stop';
    void poll(id);
  } catch (e) {
    cap?.stop();
    cap = null;
    $('status').textContent = '';
    fail(e);
  }
}

async function stop(): Promise<void> {
  running = false;
  cap?.stop();
  cap = null;
  $('go').textContent = 'Start';
  $('status').textContent = 'Stopped';
  $('meter').firstElementChild!.setAttribute('style', 'width:0');
  await api('stop', { id }).catch(() => undefined);
}

/** Fetches new rows as long as the session runs. */
async function poll(mine: string): Promise<void> {
  while (running && id === mine) {
    try {
      const r = await api('poll', { id, from: total });
      if (r.error) fail(new Error(r.error));
      if (r.stopped) { await stop(); return; }
      if (r.frames) {
        append(Uint8Array.from(atob(r.rows), (c) => c.charCodeAt(0)), r.frames);
        clockOffset = Math.min(clockOffset + 0.0005, performance.now() / 1000 - total / index.fps);
      }
      if (r.peak > 0.0005) lastSound = performance.now();
      const db = r.peak > 0 ? Math.max(0, 1 + (20 * Math.log10(r.peak)) / 60) : 0;
      ($('meter').firstElementChild as HTMLElement).style.width = `${Math.round(db * 100)}%`;
      const quiet = performance.now() - lastSound > 4000;
      $('status').textContent = !total && !quiet ? 'Waiting for sound…'
        : quiet ? ($<HTMLSelectElement>('source').value === 'system'
          ? 'No sound arrives. Is something playing? Otherwise allow “Pattern Live” in System Settings → Privacy & Security → Screen & System Audio Recording, then start again.'
          : 'No sound arrives from this input.')
          : `Listening · ${r.ms} ms per update${r.backlog > 1 ? ` · ${r.backlog} s behind` : ''}`;
    } catch (e) { fail(e); }
    await new Promise((ok) => setTimeout(ok, POLL_MS));
  }
}

// ── Test recordings ─────────────────────────────────────────────────────────

/** While a recording runs: when the user pressed the space bar (seconds since its start). */
let taps: number[] | null = null;
let tapeStart = 0; // performance.now() / 1000 when the server began to record

/** Starts a recording, or stores the running one with a title. */
async function toggleRecording(): Promise<void> {
  const button = $('rec');
  try {
    if (!taps) {
      if (!running) await start();
      if (!running) return;
      const asked = performance.now();
      await api('record', { id });
      tapeStart = (asked + performance.now()) / 2000;
      taps = [];
    } else {
      const title = window.prompt('Which song was that?', recall('title') ?? '') ?? '';
      remember('title', title);
      const r = await api('save', { id }, JSON.stringify({ title, taps }));
      taps = null;
      $('recinfo').textContent = `Stored ${r.seconds} s with ${r.taps} taps on this Mac.`;
    }
  } catch (e) { taps = null; fail(e); }
  button.textContent = taps ? 'Stop recording' : 'Record';
  button.classList.toggle('on', !!taps);
  if (taps) $('recinfo').textContent = 'Recording. Press the space bar wherever the light should have reacted.';
}

/** Space bar = "light here". */
function tap(e: KeyboardEvent): void {
  if (e.code !== 'Space' || !taps || e.repeat) return;
  e.preventDefault();
  taps.push(performance.now() / 1000 - tapeStart);
  $('recinfo').textContent = `Recording, ${taps.length} taps.`;
}

// ── Setup ───────────────────────────────────────────────────────────────────

/** Fills the source list: computer audio, shared tab, input devices (names appear once access was allowed). */
async function listSources(): Promise<void> {
  const sel = $<HTMLSelectElement>('source');
  const was = sel.value || recall('source') || 'system';
  sel.textContent = '';
  sel.add(new Option('Computer audio (Spotify, any app)', 'system'));
  const inputs = (await navigator.mediaDevices?.enumerateDevices().catch(() => []) ?? []).filter((d) => d.kind === 'audioinput');
  if (inputs.some((d) => d.label)) {
    for (const d of inputs) if (d.deviceId !== 'default') sel.add(new Option(d.label, d.deviceId));
  } else sel.add(new Option('Microphone (default input)', 'default'));
  if ('chrome' in window) sel.add(new Option('Browser tab', 'tab'));
  sel.value = [...sel.options].some((o) => o.value === was) ? was : sel.options[0].value;
}

function setTheme(theme: string): void {
  document.documentElement.dataset.theme = theme;
  try { localStorage.setItem('pattern-view-theme', theme); } catch { /* private mode */ }
  pal = readPalette();
  $('theme').textContent = theme === 'dark' ? 'Light theme' : 'Dark theme';
  redraw();
}

async function main(): Promise<void> {
  try { index = await loadIndex(); } catch (e) { fail(e); return; }
  app = { index, scene: null, tl, audio: null as unknown as HTMLAudioElement, run: '', redraw, seek: () => undefined };
  const runs = $<HTMLSelectElement>('run');
  for (const r of index.runs) runs.add(new Option(r.label, r.name));
  const wanted = recall('run');
  app.run = index.runs.some((r) => r.name === wanted) ? wanted! : index.runs[0].name;
  runs.value = app.run;
  $<HTMLInputElement>('sweep').value = recall('sweep') ?? '30';
  for (const ch of index.channels) history[ch] = new Uint8Array(0);
  controls = new Controls(app, $('controls'));
  strip = new LiveStrip(app, $('live'));
  beatStrip = new BeatStrip($('beatstrip'));
  let theme = 'light';
  try { theme = localStorage.getItem('pattern-view-theme') ?? (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'); } catch { /* keep light */ }
  setTheme(theme);
  newSweep();
  await listSources();
  $('go').addEventListener('click', () => void (running ? stop() : start()));
  $('rec').addEventListener('click', () => { ($('rec') as HTMLButtonElement).blur(); void toggleRecording(); });
  window.addEventListener('keydown', tap);
  $('theme').addEventListener('click', () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'));
  $('source').addEventListener('change', () => { if (running) void stop().then(start); });
  runs.addEventListener('change', () => {
    app.run = runs.value;
    remember('run', app.run);
    controls.loadRun();
    controls.apply();
    if (running) void api('run', { id, run: app.run }).catch(fail);
  });
  $('sweep').addEventListener('change', () => { remember('sweep', $<HTMLInputElement>('sweep').value); newSweep(); });
  new ResizeObserver(redraw).observe($('stack'));
  addEventListener('pagehide', () => { if (running) navigator.sendBeacon(`/api/live/stop?id=${id}`, new Blob(['x'])); });
  requestAnimationFrame(tick);
}

void main();

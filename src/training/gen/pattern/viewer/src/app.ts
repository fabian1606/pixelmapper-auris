/**
 * Pattern viewer: wiring of the page — track list, audio transport, the lane
 * canvas with zoom / seek, theme, and the optional panels (live strip,
 * sensitivity sliders, feedback) which mount themselves through `Extras`.
 */

import { BeatStrip } from './beat_strip';
import { loadIndex, loadTrack } from './data';
import { mountExtras, type Extras } from './extras';
import { drawLanes, drawOverview, GUTTER, readPalette, stackHeight, type Drawn, type Palette } from './lanes';
import { EVENT_INFO, Scene } from './scene';
import { clock, Timeline } from './timeline';
import type { TrackEntry, ViewIndex } from './types';

const $ = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;
const GROUPS: [TrackEntry['group'], string][] = [
  ['rec', 'Your recordings'], ['fma', 'Real music (FMA)'], ['ana', 'Real music with analyzer labels'],
  ['gen', 'Generated tracks (with ground truth)'],
];

/** Mutable page state shared with the extras. */
export interface App {
  index: ViewIndex;
  scene: Scene | null;
  tl: Timeline;
  audio: HTMLAudioElement;
  /** Name of the model run on screen. */
  run: string;
  /** Redraws the lanes (after thresholds, visibility, feedback or zoom changed). */
  redraw(): void;
  seek(t: number): void;
}

let pal: Palette = {};
let drawn: Drawn[] = [];
let extras: Extras | null = null;
const beatStrip = new BeatStrip($('beatstrip'));
const tl = new Timeline();
const audio = $<HTMLAudioElement>('audio');
const lanes = $<HTMLCanvasElement>('lanes');
const cursor = $<HTMLCanvasElement>('cursor');
const overview = $<HTMLCanvasElement>('overview');
const app: App = { index: null as unknown as ViewIndex, scene: null, tl, audio, run: '', redraw, seek };

// ── Canvas sizing and drawing ───────────────────────────────────────────────

/** Sizes a canvas for the device pixel ratio and returns its context (CSS-pixel coordinates). */
function prepare(canvas: HTMLCanvasElement, cssH: number): [CanvasRenderingContext2D, number] {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(cssH * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(cssH * dpr);
    canvas.style.height = `${cssH}px`;
  }
  const ctx = canvas.getContext('2d')!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return [ctx, w];
}

/** Redraws the static lanes and the overview. */
function redraw(): void {
  const s = app.scene;
  if (!s) return;
  const h = stackHeight(s);
  const [ctx, w] = prepare(lanes, h);
  tl.x0 = GUTTER;
  tl.x1 = w - 8;
  drawn = drawLanes(ctx, w, s, tl, pal);
  drawCursor();
}

/** Redraws the playhead layer and the overview (cheap; runs every animation frame while playing). */
function drawCursor(): void {
  const s = app.scene;
  if (!s) return;
  const h = stackHeight(s);
  const [ctx, w] = prepare(cursor, h);
  ctx.clearRect(0, 0, w, h);
  const t = audio.currentTime || 0;
  if (t >= tl.t0 && t <= tl.t1) {
    ctx.fillStyle = pal.playhead;
    ctx.fillRect(Math.round(tl.x(t)) - 1, 14, 2, h - 14);
  }
  const [octx, ow] = prepare(overview, 44);
  drawOverview(octx, ow, 44, s, tl, pal, t);
  $('clock').textContent = clock(t, true);
  $('now-state').textContent = s.stateAt(t);
  beatStrip.show(s.beats, t);
}

/** Animation loop while the audio plays. */
function tick(): void {
  if (app.scene && !audio.paused) {
    if (tl.follow(audio.currentTime)) redraw();
    else drawCursor();
    extras?.frame(audio.currentTime);
  }
  requestAnimationFrame(tick);
}

// ── Transport ───────────────────────────────────────────────────────────────

/** Jumps to time t (seconds). */
function seek(t: number): void {
  audio.currentTime = Math.max(0, Math.min(t, tl.dur - 0.05));
  if (tl.follow(audio.currentTime)) redraw();
  drawCursor();
  extras?.frame(audio.currentTime);
}

function togglePlay(): void {
  if (audio.paused) void audio.play().catch((e) => { $('error').textContent = `Audio cannot play: ${e.message}`; });
  else audio.pause();
}

// ── Track list ──────────────────────────────────────────────────────────────

/** Builds the grouped track list. */
function renderList(current: string): void {
  const box = $('tracks');
  box.textContent = '';
  for (const [group, title] of GROUPS) {
    const items = app.index.tracks.filter((t) => t.group === group);
    if (!items.length) continue;
    const h = document.createElement('h3');
    h.textContent = title;
    box.append(h);
    for (const t of items) {
      const b = document.createElement('button');
      b.type = 'button';
      b.dataset.id = t.id;
      b.setAttribute('aria-current', String(t.id === current));
      const name = document.createElement('span');
      name.className = 'name';
      name.textContent = t.title;
      name.title = t.title;
      const meta = document.createElement('span');
      meta.className = 'meta';
      meta.textContent = [t.genre, clock(t.dur)].filter(Boolean).join(' · ');
      b.append(name, meta);
      b.addEventListener('click', () => void open(t.id));
      box.append(b);
    }
  }
}

/** Loads and shows one track with the current run. `keep`: stay at the same time and zoom (run switch). */
async function open(id: string, keep = false): Promise<void> {
  try {
    $('error').textContent = '';
    const at = keep ? audio.currentTime : 0;
    const win: [number, number] = [tl.t0, tl.t1];
    if (!keep) audio.pause();
    let track = await loadTrack(id, app.index.channels, app.run).catch(() => null);
    if (!track) {
      // This run has no prediction for the track: fall back to the first run that has one.
      const meta = await (await fetch(`data/${id}.json`, { cache: 'no-store' })).json();
      app.run = meta.runs[0];
      $<HTMLSelectElement>('run').value = app.run;
      extras?.runChanged();
      track = await loadTrack(id, app.index.channels, app.run);
    }
    app.scene = new Scene(track, app.index, extras?.thresholds() ?? {}, extras?.visible());
    if (keep) { tl.dur = track.meta.dur; tl.set(win[0], win[1]); } else {
      tl.fit(track.meta.dur);
      audio.src = track.meta.audio;
    }
    const m = track.meta;
    $('title').textContent = m.title;
    const ref = app.scene.refKind === 'truth' ? 'hollow markers = ground truth of the generator'
      : app.scene.refKind === 'analyzer' ? 'hollow markers = events of the offline analyzer' : 'no reference events for this track';
    $('subtitle').textContent = [m.genre, clock(m.dur), m.marks.length ? `${m.marks.length} of your light marks` : '', ref]
      .filter(Boolean).join(' · ');
    history.replaceState(null, '', `#${id}`);
    renderList(id);
    await extras?.trackChanged();
    redraw();
    if (keep) extras?.frame(at);
  } catch (e) {
    $('error').textContent = `Could not load ${id}: ${(e as Error).message}`;
  }
}

/** Fills the run selector and reacts to a change: same track, same position, other model. */
function bindRuns(): void {
  const sel = $<HTMLSelectElement>('run');
  for (const r of app.index.runs) sel.add(new Option(r.label, r.name));
  let saved: string | null = null;
  try { saved = localStorage.getItem('pattern-view-run'); } catch { /* private mode */ }
  const wanted = new URLSearchParams(location.search).get('run') ?? saved;
  app.run = app.index.runs.some((r) => r.name === wanted) ? wanted! : app.index.runs[0].name;
  sel.value = app.run;
  sel.addEventListener('change', () => {
    app.run = sel.value;
    try { localStorage.setItem('pattern-view-run', app.run); } catch { /* private mode */ }
    extras?.runChanged();
    if (app.scene) void open(app.scene.track.meta.id, true);
  });
}

// ── Legend and theme ────────────────────────────────────────────────────────

/** Legend of the marker shapes (SVG so it matches the canvas shapes). */
function renderLegend(): void {
  const shapes: Record<string, string> = {
    diamond: '<path d="M7 1 13 7 7 13 1 7Z"/>', up: '<path d="M7 1 13 12H1Z"/>', down: '<path d="M7 13 13 2H1Z"/>',
    dot: '<circle cx="7" cy="7" r="5"/>', ring: '<circle cx="7" cy="7" r="4.5" fill="none" stroke-width="2.5"/>',
    bar: '<rect x="5.5" y="1" width="3" height="12"/>',
  };
  $('legend').innerHTML = EVENT_INFO.map((e) =>
    `<span title="${e.hint}"><svg width="14" height="14" fill="var(--${e.type})" stroke="var(--${e.type})" stroke-width="0">${shapes[e.shape]}</svg>${e.label}</span>`,
  ).join('') + '<span>Bigger marker = bigger change · faint area = how sure the model is · dotted line = threshold</span>';
}

/** Applies a theme ('light' | 'dark') and redraws. */
function setTheme(theme: string): void {
  document.documentElement.dataset.theme = theme;
  try { localStorage.setItem('pattern-view-theme', theme); } catch { /* private mode */ }
  pal = readPalette();
  $('theme').textContent = theme === 'dark' ? 'Light theme' : 'Dark theme';
  redraw();
}

// ── Pointer and keyboard ────────────────────────────────────────────────────

function bindInput(): void {
  $('play').addEventListener('click', togglePlay);
  audio.addEventListener('play', () => { $('play').textContent = 'Pause'; });
  audio.addEventListener('pause', () => { $('play').textContent = 'Play'; drawCursor(); });
  audio.addEventListener('error', () => { $('error').textContent = 'The audio file could not be loaded.'; });
  $('fit').addEventListener('click', () => { tl.fit(tl.dur); redraw(); });
  $('theme').addEventListener('click', () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'));
  lanes.addEventListener('click', (ev) => {
    const r = lanes.getBoundingClientRect();
    const x = ev.clientX - r.left;
    const y = ev.clientY - r.top;
    const hit = drawn.find((d) => Math.hypot(d.x - x, d.y - y) <= d.r + 3);
    if (hit && extras?.select(hit.hit)) { redraw(); return; }
    if (x >= tl.x0) seek(tl.t(x));
  });
  lanes.addEventListener('wheel', (ev) => {
    const r = lanes.getBoundingClientRect();
    if (ev.ctrlKey || ev.metaKey) {
      ev.preventDefault();
      tl.zoomAt(ev.clientX - r.left, Math.exp(ev.deltaY * 0.01));
      redraw();
    } else if (Math.abs(ev.deltaX) > Math.abs(ev.deltaY)) {
      ev.preventDefault();
      tl.pan((ev.deltaX / (tl.x1 - tl.x0)) * (tl.t1 - tl.t0));
      redraw();
    }
  }, { passive: false });
  // Overview: click = jump there, drag = show that region.
  let dragFrom: number | null = null;
  const ovT = (ev: PointerEvent): number => {
    const r = overview.getBoundingClientRect();
    return Math.max(0, Math.min(tl.dur, ((ev.clientX - r.left - GUTTER) / (r.width - GUTTER - 8)) * tl.dur));
  };
  overview.addEventListener('pointerdown', (ev) => { dragFrom = ovT(ev); overview.setPointerCapture(ev.pointerId); });
  overview.addEventListener('pointermove', (ev) => {
    if (dragFrom === null) return;
    const t = ovT(ev);
    if (Math.abs(t - dragFrom) > tl.dur * 0.01) { tl.set(Math.min(t, dragFrom), Math.max(t, dragFrom)); redraw(); }
  });
  overview.addEventListener('pointerup', (ev) => {
    if (dragFrom !== null && Math.abs(ovT(ev) - dragFrom) <= tl.dur * 0.01) seek(dragFrom);
    dragFrom = null;
  });
  window.addEventListener('keydown', (ev) => {
    const tag = (ev.target as HTMLElement).tagName;
    if (tag === 'TEXTAREA' || tag === 'INPUT') return;
    if (ev.code === 'Space') { ev.preventDefault(); togglePlay(); }
    else if (ev.code === 'ArrowLeft') seek(audio.currentTime - 5);
    else if (ev.code === 'ArrowRight') seek(audio.currentTime + 5);
    else extras?.key(ev);
  });
  new ResizeObserver(() => redraw()).observe($('stack'));
}

// ── Start ───────────────────────────────────────────────────────────────────

async function main(): Promise<void> {
  let theme = 'light';
  try { theme = localStorage.getItem('pattern-view-theme') ?? (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'); } catch { /* keep light */ }
  const forced = new URLSearchParams(location.search).get('theme');
  document.documentElement.dataset.theme = forced ?? theme;
  pal = readPalette();
  $('theme').textContent = (forced ?? theme) === 'dark' ? 'Light theme' : 'Dark theme';
  try {
    app.index = await loadIndex();
  } catch (e) {
    $('error').textContent = `No viewer data yet (${(e as Error).message}). Run build_view.py.`;
    return;
  }
  $('model-info').textContent = `built ${app.index.built}`;
  renderLegend();
  bindRuns();
  extras = mountExtras(app);
  bindInput();
  const wanted = decodeURIComponent(location.hash.slice(1));
  const first = app.index.tracks.find((t) => t.id === wanted) ?? app.index.tracks[0];
  if (first) await open(first.id);
  requestAnimationFrame(tick);
  // For automated checks of the page.
  (window as unknown as { PMV: unknown }).PMV = { app, open, seek, test: extras.test };
}

void main();

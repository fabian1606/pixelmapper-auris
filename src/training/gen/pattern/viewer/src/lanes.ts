/**
 * Drawing the lanes of one track onto a canvas: time axis, loudness, beats,
 * song state, energy, tension, one lane per behaviour change (markers sized by
 * salience, the detector curve behind them, reference events below), fading,
 * repetition signals and the user's light marks.
 */

import { EVENT_INFO, STATES, type Scene, type Shape } from './scene';
import { clock, type Timeline } from './timeline';
import type { Hit } from './types';

/** Width of the label gutter left of the plot (CSS pixels). */
export const GUTTER = 132;
const AXIS_H = 20;

/** Colours read from the CSS custom properties (so both themes work). */
export interface Palette { [name: string]: string }

/** Reads the palette from the document's CSS variables. */
export function readPalette(): Palette {
  const css = getComputedStyle(document.documentElement);
  const names = ['bg', 'panel', 'text', 'muted', 'faint', 'grid', 'tension', 'switch', 'deviation', 'enter', 'leave',
    'release', 'boundary', 'fade', 'energy', 'level', 'ok', 'wrong', 'st-groove', 'st-breakdown', 'st-buildup',
    'st-drop', 'st-silence', 'playhead', 'select'];
  const out: Palette = {};
  for (const n of names) out[n] = css.getPropertyValue(`--${n}`).trim();
  return out;
}

/** One lane of the stack. */
interface Lane { id: string; label: string; sub?: string; h: number; show: (s: Scene) => boolean }

/** The lane stack (top to bottom). */
export function laneList(s: Scene): Lane[] {
  const hasRef = s.refKind !== null;
  const ev = EVENT_INFO.filter((e) => e.type !== 'release' && e.type !== 'boundary').map((e) => ({
    id: e.type, label: e.label, sub: e.hint, h: hasRef ? 50 : 38, show: (x: Scene) => x.visible[e.type],
  }));
  const always = () => true;
  return [
    { id: 'beats', label: 'Bars / beats', h: 26, show: always },
    { id: 'tension', label: 'Tension', sub: 'rises while something builds', h: 104, show: always },
    ...ev,
    { id: 'fade', label: 'Fading out', h: 16, show: (x: Scene) => x.visible.fade },
    { id: 'marks', label: 'Your light marks', h: 30, show: (x: Scene) => x.track.meta.marks.length > 0 },
    { id: 'state', label: 'Song state', sub: 'and section changes', h: hasRef ? 42 : 28, show: always },
    { id: 'energy', label: 'Energy', h: 30, show: always },
    { id: 'age', label: 'Pattern age', sub: 'bars since a change', h: 24, show: always },
    { id: 'level', label: 'Loudness', h: 32, show: always },
  ].filter((l) => l.show(s));
}

/** A drawn model marker, for hit testing. */
export interface Drawn { x: number; y: number; r: number; hit: Hit }

/** Total height of the lane canvas for a scene. */
export function stackHeight(s: Scene): number {
  return AXIS_H + laneList(s).reduce((a, l) => a + l.h + 6, 0) + 4;
}

/** Draws all lanes. Returns the model markers that were drawn (for clicks). */
export function drawLanes(ctx: CanvasRenderingContext2D, w: number, s: Scene, tl: Timeline, pal: Palette): Drawn[] {
  const drawn: Drawn[] = [];
  const h = stackHeight(s);
  ctx.clearRect(0, 0, w, h);
  ctx.font = '11px system-ui, sans-serif';
  ctx.textBaseline = 'middle';
  drawAxis(ctx, tl, pal, h);
  let y = AXIS_H;
  for (const lane of laneList(s)) {
    // Lane background + label.
    ctx.fillStyle = pal.panel;
    ctx.fillRect(tl.x0, y, tl.x1 - tl.x0, lane.h);
    ctx.fillStyle = pal.text;
    ctx.textAlign = 'left';
    ctx.font = lane.id === 'tension' ? '600 12px system-ui, sans-serif' : '11px system-ui, sans-serif';
    ctx.fillText(lane.label, 8, y + (lane.sub && lane.h >= 34 ? lane.h / 2 - 7 : lane.h / 2));
    if (lane.sub && lane.h >= 34) {
      ctx.fillStyle = pal.muted;
      ctx.font = '10px system-ui, sans-serif';
      ctx.fillText(lane.sub, 8, y + lane.h / 2 + 7, GUTTER - 14);
    }
    ctx.save();
    ctx.beginPath();
    ctx.rect(tl.x0, y, tl.x1 - tl.x0, lane.h);
    ctx.clip();
    drawLane(ctx, lane.id, y, lane.h, s, tl, pal, drawn);
    ctx.restore();
    y += lane.h + 6;
  }
  drawMarkLines(ctx, s, tl, pal, AXIS_H, y);
  return drawn;
}

/** Time axis with tick labels and faint grid lines through the stack. */
function drawAxis(ctx: CanvasRenderingContext2D, tl: Timeline, pal: Palette, h: number): void {
  const span = tl.t1 - tl.t0;
  const step = [1, 2, 5, 10, 15, 30, 60, 120].find((x) => span / x <= 12) ?? 300;
  ctx.textAlign = 'center';
  ctx.font = '10px system-ui, sans-serif';
  for (let t = Math.ceil(tl.t0 / step) * step; t <= tl.t1; t += step) {
    const x = Math.round(tl.x(t)) + 0.5;
    ctx.strokeStyle = pal.grid;
    ctx.beginPath();
    ctx.moveTo(x, AXIS_H - 4);
    ctx.lineTo(x, h);
    ctx.stroke();
    ctx.fillStyle = pal.muted;
    if (x < tl.x1 - 14) ctx.fillText(clock(t), x, 8);
  }
}

/** Dispatches to the lane's drawing code. */
function drawLane(ctx: CanvasRenderingContext2D, id: string, y: number, h: number, s: Scene, tl: Timeline, pal: Palette,
  drawn: Drawn[]): void {
  const rows = s.track.rows;
  const truth = s.track.truth;
  if (id === 'level') curve(ctx, rows.level, y, h, tl, s, pal.level, true);
  else if (id === 'energy') {
    curve(ctx, rows.energy, y, h, tl, s, pal.energy, true);
    if (truth) curve(ctx, truth.energy, y, h, tl, s, pal.text, false, true);
  } else if (id === 'beats') drawBeats(ctx, y, h, s, tl, pal);
  else if (id === 'state') drawState(ctx, y, h, s, tl, pal, drawn);
  else if (id === 'tension') drawTension(ctx, y, h, s, tl, pal, drawn);
  else if (id === 'fade') {
    ctx.fillStyle = pal.fade;
    for (const sp of s.fade) ctx.fillRect(tl.x(sp.t0), y + 3, Math.max(2, tl.x(sp.t1) - tl.x(sp.t0)), h - 6);
    if (truth) spansOf(truth.fade, s).forEach(([a, b]) => { ctx.fillStyle = pal.text; ctx.fillRect(tl.x(a), y + h - 2, tl.x(b) - tl.x(a), 2); });

  } else if (id === 'age') curve(ctx, rows.age, y, h, tl, s, pal.muted, true);
  else if (id === 'marks') drawMarks(ctx, y, h, s, tl, pal);
  else drawEventLane(ctx, id, y, h, s, tl, pal, drawn);
}

/** Polyline (optionally filled / dashed) of a uint8 row over the visible window; max per pixel column. */
function curve(ctx: CanvasRenderingContext2D, row: Uint8Array, y: number, h: number, tl: Timeline, s: Scene, color: string,
  fill: boolean, dashed = false, alpha = 1): void {
  const fps = s.track.meta.fps;
  const f0 = Math.max(0, Math.floor(tl.t0 * fps) - 1);
  const f1 = Math.min(row.length - 1, Math.ceil(tl.t1 * fps) + 1);
  const perPx = ((tl.t1 - tl.t0) * fps) / (tl.x1 - tl.x0);
  const step = Math.max(1, Math.floor(perPx));
  ctx.beginPath();
  let first = true;
  for (let f = f0; f <= f1; f += step) {
    let v = 0;
    for (let k = f; k < Math.min(f + step, row.length); k++) v = Math.max(v, row[k]);
    const px = tl.x(f / fps);
    const py = y + h - 1 - (v / 255) * (h - 3);
    if (first) { ctx.moveTo(px, py); first = false; } else ctx.lineTo(px, py);
  }
  ctx.globalAlpha = alpha;
  if (fill) {
    ctx.lineTo(tl.x(f1 / fps), y + h);
    ctx.lineTo(tl.x(f0 / fps), y + h);
    ctx.closePath();
    ctx.fillStyle = color;
    ctx.fill();
  } else {
    ctx.setLineDash(dashed ? [4, 3] : []);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.25;
    ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.globalAlpha = 1;
}

/** Spans (seconds) where a uint8 row is non-zero. */
function spansOf(row: Uint8Array, s: Scene): [number, number][] {
  const fps = s.track.meta.fps;
  const out: [number, number][] = [];
  let start = -1;
  for (let i = 0; i <= row.length; i++) {
    const on = i < row.length && row[i] > 0;
    if (on && start < 0) start = i;
    if (!on && start >= 0) { out.push([start / fps, i / fps]); start = -1; }
  }
  return out;
}

/** Beats as ticks; the first beat of every bar is tall and carries the bar number, bars alternate in shade. */
function drawBeats(ctx: CanvasRenderingContext2D, y: number, h: number, s: Scene, tl: Timeline, pal: Palette): void {
  const beats = s.beats;
  const span = tl.t1 - tl.t0;
  const perBar = (tl.x1 - tl.x0) / Math.max(1, span / 2); // rough pixels per bar
  let labelled = -99;
  // Shade of every second bar, beat by beat (a gap in the beats stays empty); first, so it never covers a number.
  ctx.fillStyle = pal.grid;
  beats.forEach((b, i) => {
    const next = beats[i + 1];
    if (b.bar % 2 === 0 && next && next.t > b.t && next.t - b.t < 1.5) ctx.fillRect(tl.x(b.t), y, tl.x(next.t) - tl.x(b.t) + 1, h);
  });
  beats.forEach((b) => {
    if (b.t < tl.t0 - 4 || b.t > tl.t1) return;
    const x = Math.round(tl.x(b.t)) + 0.5;
    const first = b.inBar === 1;
    if (!first && perBar < 26) return; // too dense: bars only
    ctx.strokeStyle = first ? pal.text : pal.faint;
    ctx.lineWidth = first ? 2 : 1;
    ctx.beginPath();
    ctx.moveTo(x, y + (first ? 0 : h * 0.55));
    ctx.lineTo(x, y + h);
    ctx.stroke();
    if (first && x - labelled > 24) {
      ctx.fillStyle = pal.text;
      ctx.font = '10px system-ui, sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText(String(b.bar), x + 4, y + 8);
      labelled = x;
    }
  });
}

/** Song-state band (most likely state per pixel column), section-change markers, truth section names. */
function drawState(ctx: CanvasRenderingContext2D, y: number, h: number, s: Scene, tl: Timeline, pal: Palette, drawn: Drawn[]): void {
  const band = s.track.meta.sections ? h - 16 : h;
  for (let x = Math.floor(tl.x0); x < tl.x1; x += 2) {
    ctx.fillStyle = pal[`st-${s.stateAt(tl.t(x + 1))}`];
    ctx.fillRect(x, y, 2, band);
  }
  if (s.visible.boundary) {
    for (const hit of s.hits.boundary) {
      const x = Math.round(tl.x(hit.t)) + 0.5;
      ctx.strokeStyle = pal.boundary;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x, y + band);
      ctx.stroke();
      drawn.push({ x, y: y + band / 2, r: 6, hit });
      verdictBadge(ctx, s, hit, x, y + 6, pal);
    }
  }
  if (s.track.meta.sections) {
    ctx.font = '10px system-ui, sans-serif';
    ctx.textAlign = 'left';
    for (const [a, b, kind] of s.track.meta.sections) {
      const xa = tl.x(a);
      ctx.strokeStyle = pal.muted;
      ctx.lineWidth = 1;
      ctx.strokeRect(Math.round(xa) + 0.5, y + band + 3.5, Math.max(1, tl.x(b) - xa - 1), 11);
      ctx.fillStyle = pal.muted;
      if (tl.x(b) - xa > 26) ctx.fillText(kind, Math.max(xa, tl.x0) + 3, y + band + 9.5, tl.x(b) - Math.max(xa, tl.x0) - 4);
    }
  }
}

/** Tension: filled curve, truth curve (dashed), release markers on top, reference releases at the bottom. */
function drawTension(ctx: CanvasRenderingContext2D, y: number, h: number, s: Scene, tl: Timeline, pal: Palette, drawn: Drawn[]): void {
  // Marked spans of the user's feedback as background tint.
  for (const sp of s.spans) {
    ctx.fillStyle = sp.verdict === 'tension' ? pal.ok : pal.wrong;
    ctx.globalAlpha = 0.16;
    ctx.fillRect(tl.x(sp.t0), y, tl.x(sp.t1) - tl.x(sp.t0), h);
    ctx.globalAlpha = 1;
  }
  ctx.strokeStyle = pal.grid;
  ctx.beginPath();
  ctx.moveTo(tl.x0, y + h / 2 + 0.5);
  ctx.lineTo(tl.x1, y + h / 2 + 0.5);
  ctx.stroke();
  curve(ctx, s.track.rows.tension, y + 14, h - 14, tl, s, pal.tension, true, false, 0.55);
  curve(ctx, s.track.rows.tension, y + 14, h - 14, tl, s, pal.tension, false);
  if (s.track.truth) curve(ctx, s.track.truth.tension, y + 14, h - 14, tl, s, pal.text, false, true);
  if (s.visible.release) {
    for (const hit of s.hits.release) marker(ctx, 'down', tl.x(hit.t), y + 9, 3 + 6 * hit.sal, pal.release, true, s, hit, pal, drawn);
    for (const ref of s.refs.release ?? []) marker(ctx, 'down', tl.x(ref.t), y + h - 7, 3 + 4 * ref.sal, pal.text, false);
    for (const ref of s.refs.buildup_start ?? []) marker(ctx, 'up', tl.x(ref.t), y + h - 7, 4, pal.text, false);
  }
}

/** One behaviour-change lane: detector curve, threshold line, model markers, reference markers below. */
function drawEventLane(ctx: CanvasRenderingContext2D, type: string, y: number, h: number, s: Scene, tl: Timeline, pal: Palette,
  drawn: Drawn[]): void {
  const info = EVENT_INFO.find((e) => e.type === type)!;
  const refH = s.refKind ? 14 : 0;
  const top = h - refH;
  curve(ctx, s.track.rows[type], y, top, tl, s, pal[type], true, false, 0.16);
  const thrY = y + top - 1 - (s.thresholds[type] ?? 0.5) * (top - 3);
  ctx.strokeStyle = pal.faint;
  ctx.setLineDash([2, 4]);
  ctx.beginPath();
  ctx.moveTo(tl.x0, Math.round(thrY) + 0.5);
  ctx.lineTo(tl.x1, Math.round(thrY) + 0.5);
  ctx.stroke();
  ctx.setLineDash([]);
  for (const hit of s.hits[type]) marker(ctx, info.shape, tl.x(hit.t), y + top / 2, 3 + 8 * hit.sal, pal[type], true, s, hit, pal, drawn);
  for (const m of s.missing.filter((x) => x.type === type)) {
    ctx.strokeStyle = pal.wrong;
    ctx.lineWidth = 2;
    ctx.strokeRect(tl.x(m.t) - 5, y + top / 2 - 5, 10, 10);
  }
  if (refH) {
    ctx.strokeStyle = pal.grid;
    ctx.beginPath();
    ctx.moveTo(tl.x0, y + top + 0.5);
    ctx.lineTo(tl.x1, y + top + 0.5);
    ctx.stroke();
    for (const ref of s.refs[type] ?? []) marker(ctx, info.shape, tl.x(ref.t), y + top + refH / 2, 2.5 + 3.5 * ref.sal, pal.text, false);
  }
}

/** Draws one marker; filled = model (registered for hit testing), hollow = reference. */
function marker(ctx: CanvasRenderingContext2D, shape: Shape, x: number, y: number, r: number, color: string, filled: boolean,
  s?: Scene, hit?: Hit, pal?: Palette, drawn?: Drawn[]): void {
  ctx.beginPath();
  if (shape === 'diamond') { ctx.moveTo(x, y - r); ctx.lineTo(x + r, y); ctx.lineTo(x, y + r); ctx.lineTo(x - r, y); ctx.closePath(); }
  else if (shape === 'up') { ctx.moveTo(x, y - r); ctx.lineTo(x + r, y + r * 0.8); ctx.lineTo(x - r, y + r * 0.8); ctx.closePath(); }
  else if (shape === 'down') { ctx.moveTo(x, y + r); ctx.lineTo(x + r, y - r * 0.8); ctx.lineTo(x - r, y - r * 0.8); ctx.closePath(); }
  else if (shape === 'bar') ctx.rect(x - 1.5, y - r, 3, 2 * r);
  else ctx.arc(x, y, shape === 'ring' ? Math.max(2, r - 1) : r, 0, Math.PI * 2);
  if (filled && shape !== 'ring') {
    ctx.fillStyle = color;
    ctx.fill();
  } else {
    ctx.strokeStyle = color;
    ctx.lineWidth = filled ? 2.5 : 1.25;
    ctx.stroke();
  }
  if (!filled || !s || !hit || !pal || !drawn) return;
  drawn.push({ x, y, r: Math.max(r, 6), hit });
  if (s.selected && s.selected.type === hit.type && s.selected.frame === hit.frame) {
    ctx.strokeStyle = pal.select;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(x, y, r + 5, 0, Math.PI * 2);
    ctx.stroke();
  }
  verdictBadge(ctx, s, hit, x, y - r - 5, pal);
}

/** Small "fits" / "wrong" badge above a judged marker. */
function verdictBadge(ctx: CanvasRenderingContext2D, s: Scene, hit: Hit, x: number, y: number, pal: Palette): void {
  const v = s.verdicts.find((k) => k.type === hit.type && Math.abs(k.t - hit.t) < 0.05);
  if (!v) return;
  ctx.strokeStyle = v.verdict === 'ok' ? pal.ok : pal.wrong;
  ctx.lineWidth = 2;
  ctx.beginPath();
  if (v.verdict === 'ok') { ctx.moveTo(x - 4, y); ctx.lineTo(x - 1, y + 3); ctx.lineTo(x + 4, y - 3); }
  else { ctx.moveTo(x - 3, y - 3); ctx.lineTo(x + 3, y + 3); ctx.moveTo(x + 3, y - 3); ctx.lineTo(x - 3, y + 3); }
  ctx.stroke();
}

/** The user's light marks as coloured flags with their tag label. */
function drawMarks(ctx: CanvasRenderingContext2D, y: number, h: number, s: Scene, tl: Timeline, pal: Palette): void {
  ctx.font = '10px system-ui, sans-serif';
  ctx.textAlign = 'left';
  const marks = s.track.meta.marks;
  marks.forEach((m, i) => {
    const x = Math.round(tl.x(m.t));
    ctx.fillStyle = m.color;
    ctx.fillRect(x - 1, y + 2, 3, h - 4);
    ctx.fillRect(x, y + 2, 8, 8);
    // The label gets the room up to the next mark at a later time; too little room = no label.
    const next = marks.slice(i + 1).find((k) => k.t > m.t + 1e-6);
    const room = (next ? tl.x(next.t) : tl.x1) - x - 16;
    if (room > ctx.measureText(m.label).width * 0.8) {
      ctx.fillStyle = pal.text;
      ctx.fillText(m.label, x + 11, y + h / 2 + 4, room);
    }
  });
}

/** Faint vertical lines of the light marks through all lanes (to compare by eye). */
function drawMarkLines(ctx: CanvasRenderingContext2D, s: Scene, tl: Timeline, pal: Palette, y0: number, y1: number): void {
  ctx.strokeStyle = pal.muted;
  ctx.globalAlpha = 0.45;
  ctx.setLineDash([3, 4]);
  ctx.lineWidth = 1;
  for (const m of s.track.meta.marks) {
    if (m.t < tl.t0 || m.t > tl.t1) continue;
    const x = Math.round(tl.x(m.t)) + 0.5;
    ctx.beginPath();
    ctx.moveTo(x, y0);
    ctx.lineTo(x, y1);
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.globalAlpha = 1;
}

/** Overview strip: loudness of the whole track with the visible window highlighted. */
export function drawOverview(ctx: CanvasRenderingContext2D, w: number, h: number, s: Scene, tl: Timeline, pal: Palette, now: number): void {
  ctx.clearRect(0, 0, w, h);
  const full = { x0: GUTTER, x1: w - 8, t0: 0, t1: tl.dur } as Timeline;
  const map = (t: number) => full.x0 + (t / tl.dur) * (full.x1 - full.x0);
  ctx.fillStyle = pal.panel;
  ctx.fillRect(full.x0, 0, full.x1 - full.x0, h);
  const row = s.track.rows.level;
  const ten = s.track.rows.tension;
  for (let x = Math.floor(full.x0); x < full.x1; x++) {
    const f0 = Math.floor(((x - full.x0) / (full.x1 - full.x0)) * row.length);
    const f1 = Math.max(f0 + 1, Math.floor(((x + 1 - full.x0) / (full.x1 - full.x0)) * row.length));
    let v = 0;
    let tv = 0;
    for (let f = f0; f < Math.min(f1, row.length); f++) { v = Math.max(v, row[f]); tv = Math.max(tv, ten[f]); }
    ctx.fillStyle = pal.level;
    ctx.fillRect(x, h - (v / 255) * (h - 2), 1, (v / 255) * (h - 2));
    ctx.fillStyle = pal.tension;
    ctx.fillRect(x, 0, 1, (tv / 255) * 6 + (tv > 20 ? 1 : 0));
  }
  ctx.fillStyle = pal.text;
  ctx.font = '11px system-ui, sans-serif';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText('Whole track', 8, h / 2);
  ctx.strokeStyle = pal.select;
  ctx.lineWidth = 2;
  ctx.strokeRect(map(tl.t0) + 1, 1, Math.max(3, map(tl.t1) - map(tl.t0) - 2), h - 2);
  ctx.fillStyle = pal.playhead;
  ctx.fillRect(Math.round(map(now)), 0, 2, h);
}

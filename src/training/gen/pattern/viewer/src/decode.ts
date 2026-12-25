/**
 * From per-frame probabilities to events — the same rules as decode.py (stream_events): the first local maximum at or above
 * the threshold is an event; the next one of its type needs `minDistS` and a curve that has fallen below FALL of its height
 * in between: one hump = one event. Section boundaries still use the strongest maximum within 2 s.
 */

import type { EventType, Hit, Span, Track } from './types';

/** Local maxima >= thr (0..255), greedily thinned to `minDist` frames, highest first. */
export function pickPeaks(row: Uint8Array, thr: number, minDist: number): number[] {
  const n = row.length;
  const cand: number[] = [];
  for (let i = 0; i < n; i++) {
    const left = i > 0 ? row[i - 1] : -1;
    const right = i < n - 1 ? row[i + 1] : -1;
    if (row[i] >= thr && row[i] >= left && row[i] > right) cand.push(i);
  }
  if (minDist <= 1) return cand;
  const order = cand.slice().sort((a, b) => row[b] - row[a] || a - b);
  const taken = new Uint8Array(n);
  const keep: number[] = [];
  for (const c of order) {
    let free = true;
    for (let j = Math.max(0, c - minDist + 1); j < Math.min(n, c + minDist); j++) {
      if (taken[j]) { free = false; break; }
    }
    if (free) { keep.push(c); taken[c] = 1; }
  }
  return keep.sort((a, b) => a - b);
}

export const FALL = 0.6;

/** One event per hump (decode.py stream_events with fall = FALL): frames of the peaks. */
export function firstPeaks(row: Uint8Array, thr: number, minDist: number): number[] {
  const out: number[] = [];
  let armed = true;
  let top = 0;
  for (let t = 1; t < row.length; t++) {
    const v = row[t - 1];
    if (!armed) {
      top = Math.max(top, v);
      if (v < FALL * top) armed = true;
    }
    if (!armed || v < thr || v <= row[t] || (t > 1 && v < row[t - 2])) continue;
    if (out.length && t - 1 - out[out.length - 1] < minDist) continue;
    out.push(t - 1);
    armed = false;
    top = v;
  }
  return out;
}

/** Events of one type at the given threshold (0..1). */
export function decodeType(track: Track, type: EventType, threshold: number, minDistS: number): Hit[] {
  const row = track.rows[type];
  const sal = track.rows[`sal.${type}`];
  const fps = track.meta.fps;
  // Section boundaries keep the probe's 2 s minimum distance.
  const minDist = Math.round((type === 'boundary' ? 2 : minDistS) * fps);
  return (type === 'boundary' ? pickPeaks : firstPeaks)(row, Math.max(1, Math.round(threshold * 255)), minDist).map((f) => ({
    type, frame: f, t: f / fps, prob: row[f] / 255, sal: sal ? sal[f] / 255 : 0.5,
  }));
}

/** Runs of a frame detector at or above the threshold (gaps <= 1 s closed, runs < 1 s dropped). */
export function decodeSpans(row: Uint8Array, threshold: number, fps: number): Span[] {
  const thr = Math.max(1, Math.round(threshold * 255));
  const gap = Math.round(fps);
  const raw: [number, number][] = [];
  let start = -1;
  for (let i = 0; i <= row.length; i++) {
    const on = i < row.length && row[i] >= thr;
    if (on && start < 0) start = i;
    if (!on && start >= 0) {
      if (raw.length && start - raw[raw.length - 1][1] <= gap) raw[raw.length - 1][1] = i;
      else raw.push([start, i]);
      start = -1;
    }
  }
  return raw.filter(([a, b]) => b - a >= gap).map(([a, b]) => ({ t0: a / fps, t1: b / fps }));
}

/** Frames where a truth impulse row is set -> hits (salience = value / 255). */
export function truthHits(row: Uint8Array, type: EventType, fps: number): Hit[] {
  const out: Hit[] = [];
  for (let i = 0; i < row.length; i++) {
    if (row[i] > 0) out.push({ type, frame: i, t: i / fps, prob: 1, sal: row[i] / 255 });
  }
  return out;
}

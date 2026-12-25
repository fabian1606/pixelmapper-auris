/**
 * From beat / downbeat evidence to a bar grid: which beat of which bar.
 * A tracker's downbeats jump now and then; the grid therefore keeps counting
 * and only moves its "one" when the evidence of the last bars says so.
 * Causal: a beat's place depends on earlier beats only (same result live).
 */

/** One beat with its place in the bar. */
export interface Beat { t: number; inBar: number; bar: number; meter: number }

/** A beat as a tracker reports it: time and how much it looks like a downbeat (0..1). */
export interface RawBeat { t: number; down: number }

const MEMORY = 16; // beats of evidence for the position of the "one"

/** Beats of the model's own grid heads (rows 0..255). */
export function modelBeats(rows: Record<string, Uint8Array>, fps: number, from = 0, to = rows.beat.length): RawBeat[] {
  const { beat, downbeat } = rows;
  const out: RawBeat[] = [];
  const minDist = Math.round(0.27 * fps);
  let last = -99;
  for (let f = Math.max(1, from); f < to - 1; f++) {
    if (beat[f] < 90 || beat[f] < beat[f - 1] || beat[f] <= beat[f + 1]) continue;
    let down = 0;
    for (let k = Math.max(0, f - 2); k <= Math.min(to - 1, f + 2); k++) down = Math.max(down, downbeat[k] / 255);
    // Two peaks closer than any real beat: the stronger one counts.
    if (f - last < minDist) {
      if (beat[f] <= beat[last]) continue;
      out.pop();
    }
    out.push({ t: f / fps, down });
    last = f;
  }
  return out;
}

/** Median of the last beat intervals = current beat length in seconds. */
export function beatLength(beats: { t: number }[], end = beats.length): number {
  const d: number[] = [];
  for (let i = Math.max(1, end - 12); i < end; i++) d.push(beats[i].t - beats[i - 1].t);
  const ok = d.filter((x) => x > 0.2 && x < 1.6).sort((a, b) => a - b);
  return ok.length ? ok[ok.length >> 1] : 0.5;
}

/** Places every beat in a bar of 4 (or 3, when three clearly fits better). */
export function barGrid(raw: RawBeat[]): Beat[] {
  const out: Beat[] = [];
  const idx: number[] = []; // running beat number; missed beats leave a gap
  let bar = 0;
  let phase = 0;
  let meter = 4;
  raw.forEach((b, i) => {
    const len = beatLength(raw, i);
    const gap = i ? b.t - raw[i - 1].t : 0;
    idx.push(i ? idx[i - 1] + Math.max(1, Math.min(8, Math.round(gap / len))) : 0);
    // Evidence per possible "one" over the last beats, newer beats count more.
    const score = (m: number): number[] => {
      const sum = new Array<number>(m).fill(0);
      const n = new Array<number>(m).fill(1e-6);
      for (let k = Math.max(0, i - MEMORY + 1); k <= i; k++) {
        const w = 0.93 ** (i - k);
        sum[idx[k] % m] += w * raw[k].down;
        n[idx[k] % m] += w;
      }
      return sum.map((v, j) => v / n[j]);
    };
    const contrast = (v: number[]): number => Math.max(...v) - v.reduce((a, c) => a + c, 0) / v.length;
    const s4 = score(4);
    const s3 = score(3);
    const m = i >= 11 && contrast(s3) > contrast(s4) * (meter === 3 ? 0.9 : 1.35) + 0.05 ? 3 : 4;
    const s = m === 3 ? s3 : s4;
    const best = s.indexOf(Math.max(...s));
    if (m !== meter) { meter = m; phase = best; } else if (s[best] > s[phase] * 1.25 + 0.04) phase = best;
    const inBar = ((((idx[i] - phase) % meter) + meter) % meter) + 1;
    const prev = out[i - 1];
    // A new bar starts at its first beat, also when that beat itself was missed.
    if (!prev || inBar <= prev.inBar || idx[i] - idx[i - 1] >= meter) bar++;
    out.push({ t: b.t, inBar, bar, meter });
  });
  return out;
}

/** Bar, beat and tempo at time t; carries on counting for up to two bars after the last beat. */
export function beatAt(beats: Beat[], t: number): { bar: number; inBar: number; meter: number; since: number; len: number; sure: boolean } | null {
  let lo = 0;
  let hi = beats.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (beats[m].t <= t) lo = m + 1; else hi = m; }
  if (!lo) return null;
  const b = beats[lo - 1];
  const len = beatLength(beats, lo);
  const ahead = Math.floor((t - b.t) / len + 0.08);
  if (ahead > 2 * b.meter) return null;
  const pos = b.inBar - 1 + ahead;
  return { bar: b.bar + Math.floor(pos / b.meter), inBar: (pos % b.meter) + 1, meter: b.meter, since: Math.max(0, t - b.t - ahead * len), len, sure: ahead <= 1 };
}

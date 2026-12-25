/**
 * Beats and bars from the model's beat / downbeat curves, assuming that music keeps its tempo and its bar.
 *
 * A bar-pointer model (Whiteley 2006, Krebs 2015) run forwards only: every possible (tempo, beat of the bar,
 * position inside the beat) has a probability that moves on with time, tempo may only drift a little from beat to
 * beat, and each new model value raises the positions it agrees with. A peak where the last bars expect a beat
 * therefore counts a lot, one in between hardly at all, and missing beats are carried on. Causal: `push` one frame,
 * get the beat that starts now (same result live and offline).
 */

import type { Beat } from './beats';

export interface TrackerOptions {
  /** Sub-steps per model frame (finer tempo grid than 21.5 fps allows). */
  sub: number;
  minBpm: number;
  maxBpm: number;
  /** How strongly the tempo is held (higher = steadier). */
  steady: number;
  /** One beat in `narrow` is the part where a beat peak is expected. */
  narrow: number;
  /** Prior weight of bars of three. */
  three: number;
  /** Floor of the evidence: how little a single value can prove (0 = trusts every value). */
  floor: number;
  /** The count only moves to another position when that one is this many times more likely than carrying on. */
  hold: number;
  /** Exponent on the downbeat evidence. */
  down: number;
}

export const TRACKER: TrackerOptions = { sub: 4, minBpm: 68, maxBpm: 190, steady: 200, narrow: 8, three: 0.06, floor: 0.03, down: 1, hold: 1000 };

/** The expected part starts one model frame before the beat itself (a model peak is about three frames wide). */
const LEAD = 1; // model frames

/** All positions of one tempo and meter; a ring per beat, so moving on costs nothing. */
interface Lane { n: number; meter: number; cells: Float64Array; head: number; edge: number; wrap: Float64Array }

export class BarTracker {
  private lanes: Lane[] = [];
  /** Per meter: lanes by tempo, and for each lane the tempi a beat may come from with their weight. */
  private groups: { meter: number; lanes: Lane[]; from: { i: number; w: number }[][] }[] = [];
  private prevBeat = 0;
  private prevDown = 0;
  private step = 0;
  private lastBeat = -1e9;
  private bar = 0;
  /** Where the count is now: beats since the "one" (with fraction), its tempo in sub-steps and its meter. */
  private at = { beats: 0, n: 0, meter: 4 };
  private lastInBar = 0;
  private readonly rate: number;
  private readonly o: TrackerOptions;

  constructor(fps: number, options: Partial<TrackerOptions> = {}) {
    this.o = { ...TRACKER, ...options };
    this.rate = fps * this.o.sub;
    const lo = Math.round((60 * this.rate) / this.o.maxBpm);
    const hi = Math.round((60 * this.rate) / this.o.minBpm);
    for (const meter of [4, 3]) {
      const lanes: Lane[] = [];
      for (let n = lo; n <= hi; n++) {
        const start = (meter === 3 ? this.o.three : 1) / ((hi - lo + 1) * n * meter);
        lanes.push({ n, meter, cells: new Float64Array(n * meter).fill(start), head: 0, edge: Math.max(1, Math.round(n / this.o.narrow)), wrap: new Float64Array(meter) });
      }
      // Tempo changes from lane i to lane j, normalised over j.
      const sum = lanes.map((a) => lanes.reduce((s, b) => s + Math.exp(-this.o.steady * Math.abs(b.n / a.n - 1)), 0));
      const from = lanes.map((b) => lanes.flatMap((a, i) => {
        const w = Math.exp(-this.o.steady * Math.abs(b.n / a.n - 1)) / sum[i];
        return w > 1e-5 ? [{ i, w }] : [];
      }));
      this.groups.push({ meter, lanes, from });
      this.lanes.push(...lanes);
    }
  }

  /** One model frame (0..1 each). Returns the beat that starts in it, if any. */
  push(beat: number, down: number): Beat | null {
    for (let k = 1; k <= this.o.sub; k++) {
      const a = k / this.o.sub;
      this.advance(this.prevBeat + (beat - this.prevBeat) * a, this.prevDown + (down - this.prevDown) * a);
    }
    this.prevBeat = beat;
    this.prevDown = down;
    return this.read();
  }

  /** One sub-step: move every position on, let tempi mix at the beat borders, weigh with the evidence. */
  private advance(beat: number, down: number): void {
    const { floor } = this.o;
    const d = Math.min(1, down) ** this.o.down;
    // Evidence relative to "between two beats"; only the cells near a beat need a multiplication.
    const between = (1 - beat) / (this.o.narrow - 1) + floor / this.o.narrow;
    const one = (beat * d + floor * 0.5) / between;
    const other = (beat * (1 - d) + floor * 0.5) / between;
    for (const g of this.groups) {
      const J = g.lanes.length;
      for (const l of g.lanes) { // mass leaving the last cell of every beat
        l.head = (l.head + l.n - 1) % l.n; // cell p of beat b lives at b * n + (head + p) % n
        for (let b = 0; b < l.meter; b++) l.wrap[b] = l.cells[b * l.n + l.head];
      }
      for (let j = 0; j < J; j++) {
        const l = g.lanes[j];
        for (let b = 0; b < l.meter; b++) {
          const src = (b + l.meter - 1) % l.meter;
          let v = 0;
          for (const { i, w } of g.from[j]) v += w * g.lanes[i].wrap[src];
          l.cells[b * l.n + l.head] = v;
          const gain = b === 0 ? one : other;
          const base = b * l.n;
          for (let p = 0, c = l.head; p < l.edge; p++) {
            l.cells[base + c] *= gain;
            if (++c === l.n) c = 0;
          }
        }
      }
    }
    this.step++;
  }

  /** Reports a beat when the most likely position enters a new one. */
  private read(): Beat | null {
    let sum = 0;
    let top = -1;
    let at = 0;
    let lane = this.lanes[0];
    for (const l of this.lanes) {
      const c = l.cells;
      for (let i = 0; i < c.length; i++) {
        sum += c[i];
        if (c[i] > top) { top = c[i]; at = i; lane = l; }
      }
    }
    if (sum < 1e-60 || sum > 1e60) { // only to stay inside the number range
      const k = 1 / sum;
      for (const l of this.lanes) for (let i = 0; i < l.cells.length; i++) l.cells[i] *= k;
      top *= k; // compared with rescaled cells below
    }
    // Carrying on: the most likely position close to where the count should be by now, at about the same tempo.
    if (this.at.n) {
      const { meter, n } = this.at;
      const want = (this.at.beats + this.o.sub / n) % meter;
      let near = -1;
      let nearAt = 0;
      let nearLane = lane;
      for (const l of this.lanes) {
        if (l.meter !== meter || Math.abs(l.n / n - 1) > 0.08) continue;
        const reach = Math.ceil(l.n * 0.12);
        const mid = Math.round(want * l.n);
        for (let k = mid - reach; k <= mid + reach; k++) {
          const cell = (k + l.n * meter) % (l.n * meter);
          const i = Math.floor(cell / l.n) * l.n + ((l.head + (cell % l.n)) % l.n);
          if (l.cells[i] > near) { near = l.cells[i]; nearAt = i; nearLane = l; }
        }
      }
      if (top < near * this.o.hold) { at = nearAt; lane = nearLane; }
    }
    const pos = ((at % lane.n) - lane.head + lane.n) % lane.n;
    this.at = { beats: Math.floor(at / lane.n) + pos / lane.n, n: lane.n, meter: lane.meter };
    const start = this.step - pos;
    if (pos > lane.n * 0.4 || start - this.lastBeat < lane.n * 0.6) return null;
    this.lastBeat = start;
    const inBar = Math.floor(at / lane.n) + 1;
    if (inBar <= this.lastInBar || !this.bar) this.bar++;
    this.lastInBar = inBar;
    return { t: Math.max(0, (start - this.o.sub + LEAD * this.o.sub) / this.rate), inBar, bar: this.bar, meter: lane.meter };
  }
}

/** Beats of a stretch of model rows (0..255). */
export function trackBars(rows: Record<string, Uint8Array>, fps: number, from = 0, to = rows.beat.length, options: Partial<TrackerOptions> = {}): Beat[] {
  const tracker = new BarTracker(fps, options);
  const out: Beat[] = [];
  for (let f = from; f < to; f++) {
    const b = tracker.push(rows.beat[f] / 255, rows.downbeat[f] / 255);
    if (b) out.push(b);
  }
  return out;
}

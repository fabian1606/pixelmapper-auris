/**
 * The visible time window of the lanes: mapping between seconds and pixels,
 * zooming around a point, panning, and following the playhead.
 */

/** Shortest window the user can zoom into (seconds). */
const MIN_SPAN = 4;

export class Timeline {
  /** Visible window in seconds. */
  t0 = 0;
  t1 = 1;
  /** Track duration in seconds. */
  dur = 1;
  /** Pixel range of the plot area (CSS pixels). */
  x0 = 0;
  x1 = 1;

  /** Shows the whole track. */
  fit(dur: number): void {
    this.dur = dur;
    this.t0 = 0;
    this.t1 = dur;
  }

  /** Seconds -> x pixel. */
  x(t: number): number {
    return this.x0 + ((t - this.t0) / (this.t1 - this.t0)) * (this.x1 - this.x0);
  }

  /** x pixel -> seconds (clamped to the track). */
  t(x: number): number {
    const t = this.t0 + ((x - this.x0) / (this.x1 - this.x0)) * (this.t1 - this.t0);
    return Math.min(this.dur, Math.max(0, t));
  }

  /** Sets the window, clamped to the track and to the minimum span. */
  set(t0: number, t1: number): void {
    let span = Math.min(this.dur, Math.max(Math.min(MIN_SPAN, this.dur), t1 - t0));
    let a = Math.max(0, Math.min(t0, this.dur - span));
    if (!Number.isFinite(a) || !Number.isFinite(span)) { a = 0; span = this.dur; }
    this.t0 = a;
    this.t1 = a + span;
  }

  /** Zooms by `factor` (< 1 = in) keeping the time under pixel `x` fixed. */
  zoomAt(x: number, factor: number): void {
    const anchor = this.t(x);
    const rel = (anchor - this.t0) / (this.t1 - this.t0);
    const span = (this.t1 - this.t0) * factor;
    this.set(anchor - rel * span, anchor - rel * span + span);
  }

  /** Moves the window by `dt` seconds. */
  pan(dt: number): void {
    this.set(this.t0 + dt, this.t1 + dt);
  }

  /** While playing: pages the window when the playhead leaves it. Returns true when it moved. */
  follow(t: number): boolean {
    if (this.t1 - this.t0 >= this.dur - 1e-6 || (t >= this.t0 && t <= this.t1)) return false;
    const span = this.t1 - this.t0;
    this.set(t - span * 0.1, t + span * 0.9);
    return true;
  }
}

/** m:ss(.d) for axis labels and the clock. */
export function clock(t: number, tenths = false): string {
  const m = Math.floor(t / 60);
  const s = t - m * 60;
  return `${m}:${(tenths ? s.toFixed(1) : Math.floor(s).toString()).padStart(tenths ? 4 : 2, '0')}`;
}

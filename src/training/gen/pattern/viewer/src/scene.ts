/**
 * Everything the lanes need to draw one track: the decoded events at the
 * current thresholds, reference events (truth / analyzer), and UI state.
 */

import { trackBars } from './bar_tracker';
import type { Beat } from './beats';
import { decodeSpans, decodeType, truthHits } from './decode';
import type { EventType, Hit, Span, Track, ViewIndex } from './types';

/** Event types in display order, with their English names and marker shapes. */
export const EVENT_INFO: { type: EventType; label: string; shape: Shape; hint: string }[] = [
  { type: 'switch', label: 'Pattern switch', shape: 'diamond', hint: 'the loop changes' },
  { type: 'deviation', label: 'Deviation / fill', shape: 'up', hint: 'one bar differs' },
  { type: 'enter', label: 'Joins', shape: 'dot', hint: 'something new starts' },
  { type: 'leave', label: 'Drops out', shape: 'ring', hint: 'something stops' },
  { type: 'release', label: 'Release', shape: 'down', hint: 'tension resolves' },
  { type: 'boundary', label: 'Section change', shape: 'bar', hint: 'a new section of the song begins' },
];
export type Shape = 'diamond' | 'up' | 'dot' | 'ring' | 'down' | 'bar';

/** Song states in channel order. */
export const STATES = ['groove', 'breakdown', 'buildup', 'drop', 'silence'] as const;

/** A user judgement shown on a marker (subset of the feedback item). */
export interface Verdict { type: string; t: number; verdict: 'ok' | 'wrong' }

export class Scene {
  track: Track;
  thresholds: Record<string, number>;
  /** Which event types are shown. */
  visible: Record<string, boolean> = {};
  hits: Record<string, Hit[]> = {};
  fade: Span[] = [];
  /** Beats with their place in the bar (model's own grid heads; the live page sets its chosen source). */
  beats: Beat[] = [];
  /** True when the page supplies `beats` itself. */
  externalBeats = false;
  /** Reference events per type: truth (generated) or analyzer (real). */
  refs: Record<string, Hit[]> = {};
  refKind: 'truth' | 'analyzer' | null = null;
  selected: Hit | null = null;
  verdicts: Verdict[] = [];
  /** "Something is missing here" marks: type + time. */
  missing: { type: string; t: number }[] = [];
  /** Tension spans the user marked. */
  spans: { t0: number; t1: number; verdict: 'tension' | 'no_tension' }[] = [];
  private minDistS: number;

  constructor(track: Track, index: ViewIndex, thresholds: Record<string, number>, visible?: Record<string, boolean>) {
    this.track = track;
    this.thresholds = thresholds;
    this.minDistS = index.minDistS;
    for (const e of EVENT_INFO) this.visible[e.type] = true;
    this.visible.fade = true;
    Object.assign(this.visible, visible ?? {});
    this.decode();
    this.buildRefs();
  }

  /** Re-decodes all events at the current thresholds. */
  decode(): void {
    for (const e of EVENT_INFO) {
      this.hits[e.type] = decodeType(this.track, e.type, this.thresholds[e.type] ?? 0.5, this.minDistS);
    }
    if (!this.externalBeats && !this.beats.length) {
      this.beats = trackBars(this.track.rows, this.track.meta.fps);
    }
    this.fade = decodeSpans(this.track.rows.fade, this.thresholds.fade ?? 0.5, this.track.meta.fps);
  }

  /** Reference events: exact truth for generated tracks, else the offline analyzer's events. */
  private buildRefs(): void {
    const { meta, truth } = this.track;
    if (truth) {
      this.refKind = 'truth';
      for (const e of EVENT_INFO) {
        const row = truth[`ev.${e.type}`];
        if (row) this.refs[e.type] = truthHits(row, e.type, meta.fps);
      }
      // Truth section starts (all but the first) as boundary references.
      this.refs.boundary = (meta.sections ?? []).slice(1).map(([t]) => ({
        type: 'boundary' as EventType, t, frame: Math.round(t * meta.fps), prob: 1, sal: 0.5,
      }));
    } else if (meta.analyzer) {
      this.refKind = 'analyzer';
      for (const [type, rows] of Object.entries(meta.analyzer)) {
        this.refs[type] = rows.map(([t, n]) => ({
          type: type as EventType, t, frame: Math.round(t * meta.fps), prob: 1, sal: Math.min(1, 0.2 + 0.2 * n),
        }));
      }
    }
  }

  /** All visible model events, sorted by time. */
  allHits(): Hit[] {
    return EVENT_INFO.filter((e) => this.visible[e.type]).flatMap((e) => this.hits[e.type]).sort((a, b) => a.t - b.t);
  }

  /** Value 0..1 of a model row at time t. */
  value(row: string, t: number): number {
    const r = this.track.rows[row];
    const f = Math.min(r.length - 1, Math.max(0, Math.round(t * this.track.meta.fps)));
    return r[f] / 255;
  }

  /** Most likely song state at time t. */
  stateAt(t: number): (typeof STATES)[number] {
    let best = 0;
    let bestV = -1;
    STATES.forEach((s, i) => {
      const v = this.value(`state.${s}`, t);
      if (v > bestV) { bestV = v; best = i; }
    });
    return STATES[best];
  }
}

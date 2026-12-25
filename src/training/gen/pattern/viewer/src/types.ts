/**
 * Data shapes of the pattern viewer (written by build_view.py).
 */

/** Event types the model detects (instrument-agnostic behaviour changes). */
export type EventType = 'switch' | 'deviation' | 'enter' | 'leave' | 'release' | 'boundary';

/** `data/index.json`. */
export interface ViewIndex {
  built: string;
  model: string;
  channels: string[];
  fps: number;
  /** Model runs that can be shown; the first is the default. */
  runs: RunInfo[];
  minDistS: number;
  tracks: TrackEntry[];
}

/** One model run of the selector. */
export interface RunInfo {
  name: string;
  label: string;
  /** Default thresholds of this run. */
  thresholds: Record<string, number>;
  /** File the defaults came from (thresholds_real.json = rate-matched on real music). */
  thresholdsSource: string | null;
}

/** One row of the track list. */
export interface TrackEntry {
  id: string;
  title: string;
  group: 'rec' | 'fma' | 'ana' | 'gen';
  genre: string;
  dur: number;
  nMarks: number;
  hasAnalyzer: boolean;
}

/** A light mark the user set on one of his recordings. */
export interface Mark { t: number; tag: string; label: string; color: string; switch: boolean }

/** `data/<id>.json`. */
export interface TrackMeta {
  id: string;
  title: string;
  group: TrackEntry['group'];
  genre: string;
  frames: number;
  fps: number;
  dur: number;
  audio: string;
  /** Runs that have predictions for this track. */
  runs: string[];
  marks: Mark[];
  /** All heard tones (melody.py): [time, MIDI pitch, onset strength, share of all sound (dB)]. */
  tones?: [number, number, number, number][];
  /** Offline-analyzer events per viewer type: [time, number of layers]. */
  analyzer: Record<string, [number, number][]> | null;
  /** Row names of `<id>.truth.bin` (generated tracks only). */
  truth: string[] | null;
  /** Truth sections [start, end, kind] (generated tracks only). */
  sections: [number, number, string][] | null;
}

/** A loaded track: meta + per-frame rows (uint8, 0..255). */
export interface Track {
  meta: TrackMeta;
  /** Model rows by channel name (`level` = loudness overview). */
  rows: Record<string, Uint8Array>;
  /** Truth rows by name, when the track is generated. */
  truth: Record<string, Uint8Array> | null;
}

/** One decoded event. */
export interface Hit {
  type: EventType;
  /** Time in seconds. */
  t: number;
  frame: number;
  /** Detector probability 0..1 at the peak. */
  prob: number;
  /** Salience 0..1 (how much of the music changed); 0.5 when the type has none. */
  sal: number;
}

/** A span [start, end) in seconds. */
export interface Span { t0: number; t1: number }

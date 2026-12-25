/**
 * Data shapes of the review mode (written by review_store.py / review_foundation.py).
 */

/** One excerpt question. */
export interface Item {
  item: string;
  n: number;
  track: string;
  genre: string;
  question: string;
  text: string;
  mark: { t?: number; t0?: number; t1?: number; a?: number; b?: number; type?: string };
  /** [t0, t1], or two windows for an A / B pair. */
  clip: number[] | number[][];
  envelope: number[] | number[][];
  audio: string;
  reason: string;
  p: number | null;
  split?: string | null;
  block?: number;
  votes: Record<string, { answer: string; score: number }>;
}

/** What the question runner needs to know about the session an item belongs to. */
export interface QuestionContext {
  session: string;
  best: string;
  thresholds: Record<string, Record<string, number>>;
  /** Show what the model versions said after each answer (daily mode only). */
  reveal: boolean;
}

/** One track of a tap-along block. */
export interface TapTrack {
  track: string;
  genre: string;
  title: string;
  audio: string;
  clip: [number, number];
  split: string;
  reason: string;
}

/** `/api/review/foundation`. */
export interface FoundationState {
  ready: boolean;
  done?: boolean;
  session?: string;
  blocks?: number;
  block?: number;
  kind?: 'tap' | 'questions';
  block_size?: number;
  items?: Item[];
  tracks?: TapTrack[];
  calibrate?: boolean;
  best?: string;
  thresholds?: Record<string, Record<string, number>>;
  budget?: { total_minutes: number; excerpts: number; tap_tracks: number };
  answers?: number;
  takes?: number;
}

/** Playback rate; 1 for people. The automated page check runs a whole session faster with `?rate=16` (stored in every take). */
export const RATE = Math.min(16, Math.max(0.5, Number(new URLSearchParams(location.search).get('rate') ?? 1) || 1));

export const $ = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;

/** Reads a CSS colour variable of the current theme. */
export function colour(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(`--${name}`).trim();
}

/** POSTs JSON and returns the parsed answer; throws with the server's message on failure. */
export async function post<T>(url: string, body: unknown): Promise<T> {
  const res = await fetch(url, { method: 'POST', body: JSON.stringify(body), headers: { 'Content-Type': 'application/json' } });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error ?? `HTTP ${res.status}`);
  return data as T;
}

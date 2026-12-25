/**
 * Loading the viewer data: index, per-track meta and the binary frame rows.
 */

import type { Track, TrackMeta, ViewIndex } from './types';

/** Fetches JSON without the HTTP cache (data is rebuilt while the page stays open). */
async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url, { cache: 'no-store' });
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return res.json() as Promise<T>;
}

/** Fetches a binary file as bytes. */
async function getBytes(url: string): Promise<Uint8Array> {
  const res = await fetch(url, { cache: 'no-store' });
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return new Uint8Array(await res.arrayBuffer());
}

/** Splits `bytes` (rows of `frames` values) into named rows. */
function splitRows(bytes: Uint8Array, names: string[], frames: number): Record<string, Uint8Array> {
  const out: Record<string, Uint8Array> = {};
  names.forEach((name, i) => { out[name] = bytes.subarray(i * frames, (i + 1) * frames); });
  return out;
}

/** The track list and the model's defaults. */
export function loadIndex(): Promise<ViewIndex> {
  return getJson<ViewIndex>('data/index.json');
}

/** One track with the frame rows of one model run (and truth rows for generated tracks). */
export async function loadTrack(id: string, channels: string[], run: string): Promise<Track> {
  const meta = await getJson<TrackMeta>(`data/${id}.json`);
  const rows = splitRows(await getBytes(`data/${run}/${id}.bin`), channels, meta.frames);
  const truth = meta.truth ? splitRows(await getBytes(`data/${id}.truth.bin`), meta.truth, meta.frames) : null;
  return { meta, rows, truth };
}

/**
 * Measures the beat / bar decoding against reference beats: `bun check_bars.ts <pred.json> [set ...]`.
 * pred.json: [{ set, name, beat, down (0..255 per frame), refB, refD (frames) }]. Compares the former per-beat grid
 * (beats.ts) with the bar tracker: F at +-70 ms, how often the count jumps, and how uneven the beats are.
 */
import { barGrid, modelBeats, type Beat } from './src/beats';
import { trackBars, type TrackerOptions } from './src/bar_tracker';

const FPS = 22050 / 1024;
interface Song { set: string; name: string; beat: number[]; down: number[]; refB: number[]; refD: number[] }

/** Hits, detections, references (one-to-one, +-tol). */
function hits(est: number[], ref: number[], tol = 0.07): [number, number, number] {
  let i = 0; let h = 0;
  for (const r of ref) {
    while (i < est.length && est[i] < r - tol) i++;
    if (i < est.length && est[i] <= r + tol) { h++; i++; }
  }
  return [h, est.length, ref.length];
}

export function score(songs: Song[], decode: (s: Song) => Beat[]): string {
  const b = [0, 0, 0]; const d = [0, 0, 0]; let jumps = 0; let odd = 0; let n = 0; let min = 0; const off: number[] = []; const per: number[] = [];
  for (const s of songs) {
    const beats = decode(s);
    const rb = s.refB.map((f) => f / FPS); const rd = s.refD.map((f) => f / FPS);
    const x = hits(beats.map((q) => q.t), rb); const y = hits(beats.filter((q) => q.inBar === 1).map((q) => q.t), rd);
    x.forEach((v, i) => { b[i] += v; }); y.forEach((v, i) => { d[i] += v; });
    per.push((2 * y[0]) / Math.max(1, y[1] + y[2]));
    min += s.beat.length / FPS / 60;
    for (let i = 1; i < beats.length; i++) {
      n++;
      if (beats[i].inBar !== (beats[i - 1].inBar % beats[i - 1].meter) + 1) jumps++;
      if (i > 1) { const p = beats[i - 1].t - beats[i - 2].t; if (Math.abs((beats[i].t - beats[i - 1].t) / p - 1) > 0.2) odd++; }
    }
    for (const q of beats) { const e = rb.reduce((m, r) => (Math.abs(r - q.t) < Math.abs(m) ? r - q.t : m), 9); if (Math.abs(e) < 0.1) off.push(-e); }
  }
  off.sort((p, q) => p - q); per.sort((p, q) => p - q);
  const f = (v: number[]): string => ((2 * v[0]) / (v[1] + v[2])).toFixed(3);
  return `beat F ${f(b)}  one F ${f(d)} (songs with one F > 0.9: ${per.filter((v) => v > 0.9).length}/${per.length})  count jumps/min ${(jumps / min).toFixed(2)}  uneven beats ${((100 * odd) / n).toFixed(1)} %  offset ${(1000 * off[off.length >> 1]).toFixed(0)} ms`;
}

const rowsOf = (s: Song): Record<string, Uint8Array> => ({ beat: Uint8Array.from(s.beat), downbeat: Uint8Array.from(s.down) });
if (import.meta.main) {
  const [file, ...sets] = process.argv.slice(2);
  const all = (await Bun.file(file).json()) as Song[];
  const tries: Partial<TrackerOptions>[] = process.env.TRIES ? JSON.parse(process.env.TRIES) : [{}];
  for (const set of sets.length ? sets : [...new Set(all.map((s) => s.set))]) {
    const songs = all.filter((s) => s.set === set);
    console.log(`${set} (${songs.length} songs)\n  before   ${score(songs, (s) => barGrid(modelBeats(rowsOf(s), FPS)))}`);
    for (const t of tries) { const t0 = performance.now(); console.log(`  tracker  ${score(songs, (s) => trackBars(rowsOf(s), FPS, 0, s.beat.length, t))}  ${JSON.stringify(t)} ${((performance.now() - t0) / songs.length).toFixed(0)} ms/song`); }
  }
}

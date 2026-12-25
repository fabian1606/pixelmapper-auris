/**
 * Headless check of the pattern viewer (Chromium via playwright-core, loaded
 * like tests/canvas-visual/browser.ts does): no page errors, audio seeks,
 * both themes render, optional panels work, screenshots for a visual check.
 *
 * Usage (repo root, server running):
 *   bun src/training/gen/pattern/viewer/check_view.ts <out-dir> [track-id ...]
 */

import { mkdirSync } from 'node:fs';
import { join, resolve } from 'node:path';

import { loadPlaywright } from '../../../../../tests/canvas-visual/browser.ts';

const URL = process.env.PATTERN_VIEW_URL ?? 'http://127.0.0.1:4190/gen/pattern/view/';
const outDir = resolve(process.argv[2] ?? '.');
const ids = process.argv.slice(3);
mkdirSync(outDir, { recursive: true });

// eslint-disable-next-line @typescript-eslint/no-explicit-any
const pw: any = await loadPlaywright();
const browser = await pw.chromium.launch({ headless: true, args: ['--autoplay-policy=no-user-gesture-required'] });
const problems: string[] = [];

/** Opens the page on one track in one theme and runs the checks. */
async function check(theme: string, id: string | null, shot: string): Promise<void> {
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 2 });
  page.on('pageerror', (e: Error) => problems.push(`[${theme}] page error: ${e.message}`));
  page.on('console', (m: { type(): string; text(): string }) => { if (m.type() === 'error') problems.push(`[${theme}] console: ${m.text()}`); });
  await page.goto(`${URL}?theme=${theme}${id ? `#${encodeURIComponent(id)}` : ''}`);
  await page.waitForFunction('window.PMV && window.PMV.app.scene !== null');
  // Audio must be seekable (needs HTTP Range on the server).
  const seek = await page.evaluate(async () => {
    const a = document.getElementById('audio') as HTMLAudioElement;
    if (a.readyState < 1) await new Promise((r) => a.addEventListener('loadedmetadata', r, { once: true }));
    const target = Math.min(a.duration * 0.6, 60);
    a.currentTime = target;
    await new Promise((r) => a.addEventListener('seeked', r, { once: true }));
    return { target, got: a.currentTime, dur: a.duration, seekable: a.seekable.length ? a.seekable.end(0) : 0 };
  });
  if (Math.abs(seek.got - seek.target) > 0.5) problems.push(`[${theme}] seek failed: ${JSON.stringify(seek)}`);
  // Playback advances the clock.
  const played = await page.evaluate(async () => {
    const a = document.getElementById('audio') as HTMLAudioElement;
    const t0 = a.currentTime;
    await a.play();
    // Up to 5 s: the first decoded chunk after a seek can take a moment.
    for (let i = 0; i < 50 && a.currentTime - t0 < 1; i++) await new Promise((r) => setTimeout(r, 100));
    a.pause();
    return a.currentTime - t0;
  });
  if (played < 0.5) problems.push(`[${theme}] playback did not advance (${played.toFixed(2)} s)`);
  // Sliders re-decode in the browser; zooming (Ctrl + wheel) narrows the window; all four groups are listed.
  const ui = await page.evaluate(() => {
    const app = (window as any).PMV.app;
    const slider = document.querySelector('input[type=range][data-type=switch]') as HTMLInputElement;
    const before = app.scene.hits.switch.length;
    const old = slider.value;
    slider.value = '100';
    slider.dispatchEvent(new Event('input'));
    const more = app.scene.hits.switch.length;
    slider.value = old;
    slider.dispatchEvent(new Event('input'));
    const lanes = document.getElementById('lanes')!;
    const r = lanes.getBoundingClientRect();
    lanes.dispatchEvent(new WheelEvent('wheel', { deltaY: -120, ctrlKey: true, clientX: r.left + r.width / 2, clientY: r.top + 50, cancelable: true }));
    const span = app.tl.t1 - app.tl.t0;
    (document.getElementById('fit') as HTMLButtonElement).click();
    return { before, more, back: app.scene.hits.switch.length, span, dur: app.tl.dur, fit: app.tl.t1 - app.tl.t0,
      groups: document.querySelectorAll('#tracks h3').length, tracks: document.querySelectorAll('#tracks button').length };
  });
  if (!(ui.more > ui.before && ui.back === ui.before)) problems.push(`[${theme}] slider did not re-decode: ${JSON.stringify(ui)}`);
  if (!(ui.span < ui.dur * 0.6 && Math.abs(ui.fit - ui.dur) < 0.01)) problems.push(`[${theme}] zoom / fit failed: ${JSON.stringify(ui)}`);
  if (ui.groups < 4) problems.push(`[${theme}] track groups missing: ${JSON.stringify(ui)}`);
  console.log(`[check] ${theme} sliders ${ui.before}->${ui.more}->${ui.back} events, zoom ${ui.span.toFixed(0)} of ${ui.dur.toFixed(0)} s, ${ui.tracks} tracks in ${ui.groups} groups`);
  // Run selector: another model on the same track, same position; judgements record the run.
  const runs = await page.evaluate(async () => {
    const app = (window as any).PMV.app;
    const sel = document.getElementById('run') as HTMLSelectElement;
    const names = [...sel.options].map((o) => o.value);
    if (names.length < 2) return { names, skipped: true };
    const first = app.run;
    const t0 = app.audio.currentTime;
    const sum = (rows: Record<string, Uint8Array>) => rows.tension.reduce((a: number, b: number) => a + b, 0);
    const before = sum(app.scene.track.rows);
    sel.value = names.find((n) => n !== first)!;
    sel.dispatchEvent(new Event('change'));
    for (let i = 0; i < 50 && app.scene.track.rows.tension.reduce((a: number, b: number) => a + b, 0) === before; i++) await new Promise((r) => setTimeout(r, 100));
    const res = { names, switched: app.run, differs: sum(app.scene.track.rows) !== before, moved: Math.abs(app.audio.currentTime - t0) };
    sel.value = first;
    sel.dispatchEvent(new Event('change'));
    for (let i = 0; i < 50 && sum(app.scene.track.rows) !== before; i++) await new Promise((r) => setTimeout(r, 100));
    return { ...res, back: app.run === first && sum(app.scene.track.rows) === before };
  });
  if (!runs.skipped && !(runs.differs && runs.back && runs.moved < 0.3)) problems.push(`[${theme}] run switch failed: ${JSON.stringify(runs)}`);
  console.log(`[check] ${theme} runs ${JSON.stringify(runs)}`);
  if (process.env.PATTERN_VIEW_FEEDBACK) await feedbackRoundTrip(page, theme);
  await page.screenshot({ path: join(outDir, shot), fullPage: true });
  if (process.env.PATTERN_VIEW_FEEDBACK === 'clean') await page.evaluate(() => (window as any).PMV.test.clear());
  console.log(`[check] ${theme} ${id ?? '(first track)'}: seek ${seek.got.toFixed(1)}/${seek.dur.toFixed(1)} s, played ${played.toFixed(2)} s -> ${shot}`);
  await page.close();
}

/** Judges an event, adds a missing mark, a tension span, rating and comment; reloads; expects them back. */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
async function feedbackRoundTrip(page: any, theme: string): Promise<void> {
  const before = await page.evaluate(() => (window as any).PMV.test.roundTrip());
  await page.reload();
  await page.waitForFunction('window.PMV && window.PMV.app.scene !== null && window.PMV.test');
  await page.waitForFunction('window.PMV.test.loaded()');
  const after = await page.evaluate(() => (window as any).PMV.test.summary());
  if (JSON.stringify(before) !== JSON.stringify(after)) problems.push(`[${theme}] feedback round trip: ${JSON.stringify(before)} != ${JSON.stringify(after)}`);
  else console.log(`[check] ${theme} feedback round trip ok: ${JSON.stringify(after)}`);
}

const list = ids.length ? ids : [null];
for (const [i, id] of list.entries()) {
  await check(i % 2 ? 'dark' : 'light', id, `view-${id ?? 'first'}-${i % 2 ? 'dark' : 'light'}.png`);
}
if (list.length === 1) await check('dark', list[0], `view-${list[0] ?? 'first'}-dark.png`);
await browser.close();
if (problems.length) {
  console.log(problems.join('\n'));
  process.exit(1);
}
console.log('[check] ok');

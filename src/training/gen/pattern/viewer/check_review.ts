/**
 * Headless check of the review mode: a full simulated session by keyboard —
 * excerpts play and stop at their end, every answer is stored, the next item
 * loads, "done" shows the dashboard, a second session asks nothing again, both themes.
 * Run it against a TEST server (serve.py --port 4191 --feedback-dir <tmp>), never the user's one.
 *
 * Usage: PATTERN_REVIEW_URL=http://127.0.0.1:4191/gen/pattern/view/review.html bun .../check_review.ts <out-dir> [n]
 */

import { mkdirSync } from 'node:fs';
import { join, resolve } from 'node:path';

import { loadPlaywright } from '../../../../../tests/canvas-visual/browser.ts';

const URL = process.env.PATTERN_REVIEW_URL ?? 'http://127.0.0.1:4191/gen/pattern/view/review.html';
const API = URL.replace(/\/gen\/pattern\/view\/.*$/, '');
const outDir = resolve(process.argv[2] ?? '.');
const n = Number(process.argv[3] ?? 8);
mkdirSync(outDir, { recursive: true });

// eslint-disable-next-line @typescript-eslint/no-explicit-any
const pw: any = await loadPlaywright();
const browser = await pw.chromium.launch({ headless: true, args: ['--autoplay-policy=no-user-gesture-required'] });
const problems: string[] = [];
const asked: string[] = [];

/** One session in one theme; returns the ids of the items asked. */
async function sessionRun(theme: string): Promise<void> {
  const page = await browser.newPage({ viewport: { width: 1100, height: 800 }, deviceScaleFactor: 2 });
  page.on('pageerror', (e: Error) => problems.push(`[${theme}] page error: ${e.message}`));
  page.on('console', (m: { type(): string; text(): string }) => { if (m.type() === 'error') problems.push(`[${theme}] console: ${m.text()}`); });
  await page.goto(`${URL}?theme=${theme}&n=${n}`);
  await page.waitForFunction('window.PMR');
  await page.screenshot({ path: join(outDir, `review-start-${theme}.png`) });
  await page.keyboard.press('Enter');
  const keys = ['j', 'f', 'Space', 'j', 'f'];
  for (let i = 0; i < n; i++) {
    await page.waitForFunction(`window.PMR.state().index === ${i} && !window.PMR.state().locked && window.PMR.state().item`);
    const st = await page.evaluate(() => (window as any).PMR.state());
    asked.push(st.item.item);
    // The excerpt must actually play inside its window.
    await page.waitForFunction('window.PMR.state().playing === 0 && window.PMR.state().time > window.PMR.state().clips[0][0] + 0.4', { timeout: 15000 })
      .catch(() => problems.push(`[${theme}] item ${i} did not start playing`));
    const t = await page.evaluate(() => (window as any).PMR.state());
    if (t.time < t.clips[0][0] - 0.2 || t.time > t.clips[0][1] + 0.5) problems.push(`[${theme}] item ${i} plays outside its clip: ${t.time} vs ${t.clips[0]}`);
    if (await page.evaluate(() => document.getElementById('reveal')!.textContent !== '')) problems.push(`[${theme}] models shown before the answer`);
    if (i === 0) await page.screenshot({ path: join(outDir, `review-item-${theme}.png`) });
    if (i === 1) { await page.keyboard.press('r'); await page.waitForTimeout(300); }
    if (i === 2) {
      // Let one excerpt run to its end: playback must stop by itself.
      await page.waitForFunction('window.PMR.state().playing === -1 || window.PMR.state().clips.length > 1', { timeout: 30000 })
        .catch(() => problems.push(`[${theme}] excerpt did not stop at its end`));
    }
    await page.keyboard.press(keys[i % keys.length]);
  }
  await page.waitForFunction('window.PMR.state().done', { timeout: 10000 }).catch(() => problems.push(`[${theme}] no done screen`));
  await page.waitForFunction('document.querySelectorAll("#dashboard table").length >= 3', { timeout: 5000 }).catch(() => problems.push(`[${theme}] no dashboard`));
  await page.screenshot({ path: join(outDir, `review-done-${theme}.png`), fullPage: true });
  await page.close();
}

const before = (await (await fetch(`${API}/api/review/stats`)).json()).n;
await sessionRun('light');
await sessionRun('dark');
const st = await (await fetch(`${API}/api/review/stats`)).json();
if (st.n - before !== 2 * n) problems.push(`stored ${st.n - before} answers, expected ${2 * n}`);
if (new Set(asked).size !== asked.length) problems.push(`an item was asked twice: ${asked.length - new Set(asked).size} repeats`);
console.log(`[check] ${st.n - before} answers stored, ${new Set(asked).size} distinct items, per type ${JSON.stringify(Object.fromEntries(Object.entries(st.per_type).map(([k, v]: any) => [k, v.n])))}`);
await browser.close();
if (problems.length) {
  console.log(problems.join('\n'));
  process.exit(1);
}
console.log('[check] ok');

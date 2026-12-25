/**
 * Headless run of the whole foundation session (fast-forwarded with ?rate=16):
 * calibration, every tap-along track (one redo), every excerpt question by
 * keyboard, the breaks, a reload inside a block and a reload in a break
 * (resumability), the end screen. Run it against a TEST server
 * (serve.py --port 4191 --feedback-dir <tmp>, plan made with review_foundation.py --prepare --feedback-dir <tmp>).
 *
 * Usage: bun src/training/gen/pattern/viewer/check_foundation.ts <out-dir>
 */

import { mkdirSync } from 'node:fs';
import { join, resolve } from 'node:path';

import { loadPlaywright } from '../../../../../tests/canvas-visual/browser.ts';

const URL = process.env.PATTERN_REVIEW_URL ?? 'http://127.0.0.1:4191/gen/pattern/view/review.html';
const outDir = resolve(process.argv[2] ?? '.');
mkdirSync(outDir, { recursive: true });

// eslint-disable-next-line @typescript-eslint/no-explicit-any
const pw: any = await loadPlaywright();
const browser = await pw.chromium.launch({ headless: true, args: ['--autoplay-policy=no-user-gesture-required'] });
const problems: string[] = [];
const t0 = Date.now();
let theme = 'light';
// eslint-disable-next-line @typescript-eslint/no-explicit-any
let page: any;
const shots = new Set<string>();
const timing: Record<string, number[]> = {};

/** Opens the page and enters the foundation session. */
async function open(): Promise<void> {
  if (page) await page.close();
  page = await browser.newPage({ viewport: { width: 1100, height: 820 }, deviceScaleFactor: 2 });
  page.on('pageerror', (e: Error) => problems.push(`page error: ${e.message}`));
  page.on('console', (m: { type(): string; text(): string }) => { if (m.type() === 'error') problems.push(`console: ${m.text()}`); });
  await page.goto(`${URL}?theme=${theme}&rate=16`);
  await page.waitForFunction('window.PMR && !document.getElementById("foundation").disabled', { timeout: 10000 });
  if (!shots.has('start')) { shots.add('start'); await page.screenshot({ path: join(outDir, 'foundation-start.png') }); }
  await page.click('#foundation');
  await page.waitForFunction('window.PMR.state().mode === "foundation"');
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
const state = (): Promise<any> => page.evaluate(() => (window as any).PMR.state());

/** One tap-along block: calibration when asked, every track with holds and a release; one redo. */
async function tapBlock(redoFirst: boolean): Promise<void> {
  let st = await state();
  if (st.tap.phase === 'calibrate') {
    await page.keyboard.press('Enter');
    await page.waitForTimeout(800 + 150);
    for (let i = 0; i < 14; i++) { await page.keyboard.press('Space'); await page.waitForTimeout(620 - 12); }
    await page.waitForFunction('window.PMR.state().tap && window.PMR.state().tap.phase === "ready"', { timeout: 8000 })
      .catch(() => problems.push('calibration did not finish'));
    st = await state();
    if (st.tap.lag === null || Math.abs(st.tap.lag) > 250) problems.push(`calibration lag implausible: ${st.tap.lag}`);
    console.log(`[check] calibration lag ${st.tap.lag} ms (headless taps are scheduled ~150 ms late)`);
  }
  const n = st.tap.n;
  for (let i = st.tap.index; i < n; i++) {
    await page.waitForFunction(`window.PMR.state().tap && window.PMR.state().tap.index === ${i} && window.PMR.state().tap.phase === "ready"`);
    await page.keyboard.press('Enter');
    await page.waitForFunction('window.PMR.state().tap.phase === "playing" && window.PMR.state().time > 1', { timeout: 15000 })
      .catch(() => problems.push(`tap track ${i} did not play`));
    if (redoFirst && i === 0) {
      await page.keyboard.down('f');
      await page.waitForTimeout(300);
      await page.keyboard.press('r'); // discard: stored as incomplete, track starts over
      await page.keyboard.up('f');
      await page.waitForFunction('window.PMR.state().tap.phase === "ready"');
      await page.keyboard.press('Enter');
      await page.waitForFunction('window.PMR.state().tap.phase === "playing" && window.PMR.state().time > 1', { timeout: 15000 });
    }
    await page.keyboard.down('f');
    await page.waitForTimeout(500);
    await page.keyboard.down('j');
    await page.waitForTimeout(400);
    await page.keyboard.up('j');
    await page.keyboard.up('f');
    await page.keyboard.press('Space');
    if (!shots.has('tap')) { shots.add('tap'); await page.screenshot({ path: join(outDir, `foundation-tap-${theme}.png`) }); }
    await page.waitForFunction('window.PMR.state().tap.phase === "finished"', { timeout: 30000 }).catch(() => problems.push(`tap track ${i} did not end`));
    const ev = (await state()).tap.events;
    if (ev !== 6) problems.push(`tap track ${i}: ${ev} key events recorded, expected 6`);
    await page.keyboard.press('Enter');
  }
}

/** One question block by keyboard; optionally a reload after `reloadAfter` answers. */
async function questionBlock(reloadAfter: number): Promise<number> {
  let answered = 0;
  for (;;) {
    const st = await state();
    if (st.paused || st.done) return answered;
    if (!st.item || st.locked) { await page.waitForTimeout(40); continue; }
    const t = Date.now();
    await page.waitForFunction('window.PMR.state().playing === 0 && window.PMR.state().time > window.PMR.state().clips[0][0] + 0.3', { timeout: 15000 })
      .catch(() => problems.push(`excerpt ${st.item.item} did not start`));
    const key = st.item.question === 'light' ? ['j', 'k', 'f', 'Space'][answered % 4] : answered % 17 === 16 ? 'b' : ['j', 'f', 'f', 'Space', 'j'][answered % 5];
    if (!shots.has(st.item.question) && ['light', 'salience', 'tension'].includes(st.item.question)) {
      shots.add(st.item.question);
      await page.screenshot({ path: join(outDir, `foundation-${st.item.question}-${theme}.png`) });
    }
    const before = st.index;
    await page.keyboard.press(key);
    await page.waitForFunction(`window.PMR.state().index !== ${before} || window.PMR.state().paused || window.PMR.state().done`, { timeout: 8000 })
      .catch(() => problems.push(`no advance after ${st.item.item}`));
    (timing[st.item.question] ??= []).push(Date.now() - t);
    answered += 1;
    if (answered === reloadAfter) {
      const left = st.size - st.index - 1;
      await open(); // reload in the middle of a block
      const again = await state();
      if (again.kind !== 'questions' || again.size !== left) problems.push(`resume inside a block: ${again.size} items left, expected ${left}`);
      else console.log(`[check] reload inside block ${again.block + 1}: continues with ${again.size} remaining items`);
    }
  }
}

await open();
let blocks = 0;
for (;;) {
  const st = await state();
  if (st.done) break;
  if (st.paused) {
    if (!shots.has('pause')) { shots.add('pause'); await page.screenshot({ path: join(outDir, 'foundation-pause.png') }); }
    if (blocks === 2) { theme = 'dark'; await open(); } // close the page in a break, come back (other theme)
    else { await page.keyboard.press('Enter'); await page.waitForFunction('!window.PMR.state().paused'); }
    continue;
  }
  if (st.kind === 'tap') await tapBlock(blocks === 0);
  else console.log(`[check] block ${st.block + 1}: ${await questionBlock(blocks === 1 ? 10 : -1)} answers`);
  blocks += 1;
  await page.waitForFunction('window.PMR.state().paused || window.PMR.state().done', { timeout: 10000 }).catch(() => problems.push(`block ${blocks} did not end`));
}
await page.waitForFunction('document.querySelectorAll("#dashboard table").length >= 3', { timeout: 5000 }).catch(() => problems.push('no dashboard at the end'));
await page.screenshot({ path: join(outDir, 'foundation-done.png'), fullPage: true });
const med = Object.fromEntries(Object.entries(timing).map(([k, v]) => [k, Math.round(v.sort((a, b) => a - b)[Math.floor(v.length / 2)])]));
console.log(`[check] ${blocks} blocks in ${((Date.now() - t0) / 60000).toFixed(1)} min (16x speed); median ms per excerpt in the test: ${JSON.stringify(med)}`);
await browser.close();
if (problems.length) {
  console.log([...new Set(problems)].join('\n'));
  process.exit(1);
}
console.log('[check] ok');

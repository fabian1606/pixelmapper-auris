/**
 * Review mode shell: the start screen, the five-minute session, and the
 * two-hour foundation session (blocks of tap-along and excerpt questions with
 * breaks; resumable because the server derives the progress from what is stored).
 */

import { QuestionRunner } from './review_questions';
import { TapRunner } from './review_tap';
import { $, type FoundationState, type Item } from './review_types';

let questions: QuestionRunner | null = null;
let tap: TapRunner | null = null;
let mode: 'start' | 'daily' | 'foundation' = 'start';
let foundation: FoundationState | null = null;
let answeredHere = 0;
let blockBase = 0; // items of the current block finished before this page load

/** Sets the header text and the thin progress bar (0..1). */
function progress(text: string, share: number): void {
  $('progress').textContent = text;
  $('bar-fill').style.width = `${Math.round(Math.min(1, Math.max(0, share)) * 100)}%`;
}

function showOnly(id: string): void {
  for (const s of ['start', 'item', 'tap', 'pause', 'done']) $(s).hidden = s !== id;
}

// ── Five minutes ────────────────────────────────────────────────────────────

/** Asks the server for a short session and runs it. */
async function beginDaily(n: number): Promise<void> {
  $('error').textContent = '';
  const res = await fetch(`/api/review/session?n=${n}`, { cache: 'no-store' });
  const data = await res.json();
  if (!res.ok || !data.items?.length) {
    $('error').textContent = data.error ?? 'No excerpts left to ask about.';
    return;
  }
  mode = 'daily';
  showOnly('item');
  const items = data.items as Item[];
  progress(`1 / ${items.length}`, 0);
  questions = new QuestionRunner(items, { session: data.session, best: data.best, thresholds: data.thresholds, reveal: true },
    (done) => { answeredHere += 1; progress(`${Math.min(done + 1, items.length)} / ${items.length}`, done / items.length); },
    () => void finish('Done for today'));
  questions.start();
}

// ── Foundation session ──────────────────────────────────────────────────────

/** Loads the state of the foundation session and runs its next block (or shows the end). */
async function nextBlock(): Promise<void> {
  $('error').textContent = '';
  const st = await (await fetch('/api/review/foundation', { cache: 'no-store' })).json() as FoundationState & { error?: string };
  if (st.error || !st.ready) { $('error').textContent = st.error ?? 'The foundation session is not ready yet.'; return; }
  foundation = st;
  mode = 'foundation';
  if (st.done) { void finish('Foundation session complete'); return; }
  const label = `Block ${st.block! + 1} of ${st.blocks}`;
  const left = st.kind === 'tap' ? st.tracks!.length : st.items!.length;
  blockBase = st.block_size! - left;
  const tick = (done: number): void => {
    answeredHere += 1;
    progress(`${label} · ${blockBase + done} / ${st.block_size}`, (st.block! + (blockBase + done) / st.block_size!) / st.blocks!);
  };
  progress(`${label} · ${blockBase} / ${st.block_size}`, (st.block! + blockBase / st.block_size!) / st.blocks!);
  if (st.kind === 'tap') {
    showOnly('tap');
    tap = new TapRunner(st.tracks!, { calibrate: !!st.calibrate, block: st.block!, session: st.session! }, tick, () => pause(st));
    tap.start();
  } else {
    showOnly('item');
    questions = new QuestionRunner(st.items!, { session: st.session!, best: st.best!, thresholds: st.thresholds!, reveal: false }, tick,
      () => pause(st));
    questions.start();
  }
}

/** Break between two blocks. */
function pause(st: FoundationState): void {
  questions = null;
  tap = null;
  if (st.block! + 1 >= st.blocks!) { void finish('Foundation session complete'); return; }
  showOnly('pause');
  $('pause-title').textContent = `Block ${st.block! + 1} of ${st.blocks} done`;
  $('pause-text').textContent = 'Take a short break — stand up, drink something. Everything so far is stored. '
    + 'You can also close the page and come back another time; the session continues where you stopped.';
  progress(`Break after block ${st.block! + 1} of ${st.blocks}`, (st.block! + 1) / st.blocks!);
}

// ── End and dashboard ───────────────────────────────────────────────────────

/** End of a session: counts and the small dashboard. */
async function finish(title: string): Promise<void> {
  questions = null;
  tap = null;
  showOnly('done');
  progress('', mode === 'foundation' ? 1 : 0);
  $('done-title').textContent = title;
  $('more').hidden = mode === 'foundation';
  const st = await (await fetch('/api/review/stats', { cache: 'no-store' })).json();
  $('done-text').textContent = `${answeredHere} answers in this sitting, ${st.n} excerpt answers in total. Every answer is stored on its own and is never changed.`;
  $('dashboard').innerHTML = dashboard(st);
  mode = 'start';
}

/** Dashboard tables: answers per question type, agreement per model version, most uncertain genres. */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
function dashboard(st: any): string {
  const pct = (x: number | null): string => (x === null || x === undefined ? '–' : `${Math.round(x * 100)} %`);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const types = Object.entries(st.per_type as Record<string, any>).map(([q, v]) =>
    `<tr><td>${q}</td><td>${v.n}</td><td>${(v.yes ?? 0) + (v.yes_big ?? 0)}${v.a !== undefined || v.b !== undefined ? ` (A ${v.a ?? 0} / B ${v.b ?? 0})` : ''}</td><td>${v.no ?? 0}</td><td>${v.unsure ?? 0}</td><td>${v.bad ?? 0}</td><td>${v.random}</td></tr>`).join('');
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const runs = Object.entries(st.runs as Record<string, any>).map(([r, v]) =>
    `<tr><td>${r}</td><td>${pct(v.all.agree)} of ${v.all.n}</td><td>${pct(v.random.agree)} of ${v.random.n}</td></tr>`).join('');
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const genres = Object.entries(st.unsure_by_genre as Record<string, any>).sort((a, b) => b[1].unsure - a[1].unsure).map(([g, v]) =>
    `<tr><td>${g}</td><td>${v.n}</td><td>${pct(v.unsure)}</td><td>${pct(v.versions_disagree)}</td></tr>`).join('');
  const cons = st.consistency ? `<p class="muted">Repeated excerpts answered the same way: ${pct(st.consistency.same_answer)} of ${st.consistency.n}.</p>` : '';
  return `<h3>Your answers</h3><table><tr><th>Question</th><th>Answers</th><th>Yes</th><th>No</th><th>Unsure</th><th>Bad question</th><th>Random spots</th></tr>${types}</table>
    <h3>Agreement of each model version with you</h3>
    <table><tr><th>Model</th><th>All answers</th><th>Random spots only (unbiased)</th></tr>${runs}</table>
    <p class="muted">Most excerpts are picked where the versions disagree, so “all answers” is harder than average music. Below about 100 answers these numbers are rough.</p>
    <h3>Where it is hardest</h3><table><tr><th>Genre</th><th>Answers</th><th>You were unsure</th><th>Versions disagreed</th></tr>${genres}</table>${cons}`;
}

// ── Start ───────────────────────────────────────────────────────────────────

/** Fills the start screen: answers so far, state of the foundation session. */
async function startScreen(): Promise<void> {
  try {
    const st = await (await fetch('/api/review/stats', { cache: 'no-store' })).json();
    $('today').textContent = st.n ? `${st.n} answers so far.` : 'No answers yet.';
    const f = await (await fetch('/api/review/foundation', { cache: 'no-store' })).json() as FoundationState;
    const btn = $<HTMLButtonElement>('foundation');
    if (!f.ready) {
      btn.disabled = true;
      btn.textContent = 'Not ready yet';
      $('foundation-info').textContent = 'The model versions for it are still being prepared.';
    } else if (f.done) {
      btn.disabled = true;
      btn.textContent = 'Completed';
      $('foundation-info').textContent = `${f.answers} answers and ${f.takes} tapped tracks are stored.`;
    } else {
      btn.disabled = false;
      const begun = (f.answers ?? 0) + (f.takes ?? 0) > 0;
      btn.textContent = begun ? `Continue — block ${f.block! + 1} of ${f.blocks}` : 'Start the foundation session';
      btn.classList.add('primary');
      $('foundation-info').textContent = `About ${Math.round(f.budget!.total_minutes / 5) * 5} minutes: ${f.budget!.tap_tracks} tracks to tap along, ${f.budget!.excerpts} excerpt questions.`;
    }
  } catch { /* server without review data */ }
}

function main(): void {
  let theme = 'light';
  try { theme = localStorage.getItem('pattern-view-theme') ?? (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'); } catch { /* keep */ }
  theme = new URLSearchParams(location.search).get('theme') ?? theme;
  document.documentElement.dataset.theme = theme;
  $('theme').textContent = theme === 'dark' ? 'Light theme' : 'Dark theme';
  $('theme').addEventListener('click', () => {
    const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = t;
    $('theme').textContent = t === 'dark' ? 'Light theme' : 'Dark theme';
    try { localStorage.setItem('pattern-view-theme', t); } catch { /* private mode */ }
  });
  const size = Number(new URLSearchParams(location.search).get('n') ?? 25);
  $('begin').addEventListener('click', () => void beginDaily(size));
  $('more').addEventListener('click', () => void beginDaily(10));
  $('foundation').addEventListener('click', () => void nextBlock());
  $('continue').addEventListener('click', () => void nextBlock());
  $('replay').addEventListener('click', () => questions?.replay());
  $('bad').addEventListener('click', () => void questions?.answer('bad'));
  const onKey = (type: 'down' | 'up') => (ev: KeyboardEvent): void => {
    if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
    if (tap?.key(ev, type)) { ev.preventDefault(); return; }
    if (type === 'up') return;
    if (questions?.key(ev)) { ev.preventDefault(); return; }
    if (ev.key === 'Enter') {
      if (!$('start').hidden) void beginDaily(size);
      else if (!$('pause').hidden) void nextBlock();
    }
  };
  window.addEventListener('keydown', onKey('down'));
  window.addEventListener('keyup', onKey('up'));
  const loop = (now: number): void => {
    questions?.frame(now);
    tap?.frame();
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
  void startScreen();
  // For the automated page check.
  (window as unknown as { PMR: unknown }).PMR = {
    state: () => ({
      mode, index: questions?.index ?? -1, size: questions?.items.length ?? 0, locked: questions?.locked ?? false,
      playing: questions?.playing ?? -1, item: questions?.item ?? null, clips: questions?.clips ?? [],
      done: !$('done').hidden, paused: !$('pause').hidden, answered: answeredHere, time: $<HTMLAudioElement>('audio').currentTime,
      block: foundation?.block ?? null, kind: foundation?.kind ?? null,
      tap: tap ? { index: tap.index, phase: tap.phase, n: tap.tracks.length, events: tap.events.length, lag: tap.lag?.lag_ms ?? null, track: tap.track } : null,
    }),
  };
}

main();

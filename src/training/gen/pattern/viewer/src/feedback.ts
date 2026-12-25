/**
 * The user's judgement while listening: "This fits" / "Wrong" on a detected
 * event, "Something is missing here" at the playhead, tension spans, a 1–5
 * rating and a comment per track. Every change is saved at once through the
 * server (PUT /api/feedback/<track>, format: feedback.py); reloading shows it again.
 */

import type { App } from './app';
import { EVENT_INFO } from './scene';
import { clock } from './timeline';
import type { Hit } from './types';

/** One stored judgement (see feedback.py). */
interface Item {
  id: string;
  kind: 'event' | 'missing' | 'span';
  verdict?: 'ok' | 'wrong' | 'tension' | 'no_tension';
  type?: string;
  t?: number;
  t0?: number;
  t1?: number;
  salience?: number;
  prob?: number;
  threshold?: number;
  model?: string;
  created?: string;
}
interface Doc { rating: number | null; comment: string; items: Item[] }

const LABEL: Record<string, string> = Object.fromEntries(EVENT_INFO.map((e) => [e.type, e.label]));
/** How long after an event "the last event" stays the target of the fits / wrong keys (seconds). */
const RECENT_S = 4;

export class Feedback {
  private doc: Doc = { rating: null, comment: '', items: [] };
  private ready = false;
  private target: Hit | null = null;
  private selected: Hit | null = null;
  private spanStart: { verdict: 'tension' | 'no_tension'; t: number } | null = null;
  private saveTimer = 0;
  private pending: Promise<void> = Promise.resolve();
  private el: Record<string, HTMLElement> = {};

  constructor(private app: App, box: HTMLElement, private thresholds: () => Record<string, number>) {
    box.innerHTML = `
      <h3>Your judgement <span id="saved"></span></h3>
      <div class="fb-line"><span class="what" id="fb-what"></span>
        <button type="button" id="fb-ok">This fits <kbd>P</kbd></button>
        <button type="button" id="fb-wrong">Wrong <kbd>F</kbd></button></div>
      <div class="fb-line"><select id="fb-type" aria-label="What is missing">
        ${EVENT_INFO.map((e) => `<option value="${e.type}">${e.label}</option>`).join('')}</select>
        <button type="button" id="fb-missing">Something is missing here <kbd>M</kbd></button></div>
      <div class="fb-line">
        <button type="button" id="fb-tension" aria-pressed="false">Tension is building here</button>
        <button type="button" id="fb-notension" aria-pressed="false">No tension here</button>
        <span class="muted" id="fb-span-hint">press at the start, press again at the end</span></div>
      <div class="fb-line stars"><span>Overall for this track:</span>
        ${[1, 2, 3, 4, 5].map((n) => `<button type="button" data-rate="${n}" aria-pressed="false">${n}</button>`).join('')}
        <span class="muted">1 = useless · 5 = what I want</span></div>
      <textarea id="fb-comment" placeholder="Comment on this track (optional)"></textarea>
      <ul id="fb-list"></ul>`;
    for (const id of ['saved', 'fb-what', 'fb-ok', 'fb-wrong', 'fb-type', 'fb-missing', 'fb-tension', 'fb-notension', 'fb-span-hint',
      'fb-comment', 'fb-list']) this.el[id] = document.getElementById(id)!;
    this.el['fb-ok'].addEventListener('click', () => this.judge('ok'));
    this.el['fb-wrong'].addEventListener('click', () => this.judge('wrong'));
    this.el['fb-missing'].addEventListener('click', () => this.addMissing());
    this.el['fb-tension'].addEventListener('click', () => this.toggleSpan('tension'));
    this.el['fb-notension'].addEventListener('click', () => this.toggleSpan('no_tension'));
    box.querySelectorAll<HTMLButtonElement>('[data-rate]').forEach((b) => b.addEventListener('click', () => {
      const n = Number(b.dataset.rate);
      this.doc.rating = this.doc.rating === n ? null : n;
      this.changed();
    }));
    this.el['fb-comment'].addEventListener('input', () => {
      this.doc.comment = (this.el['fb-comment'] as HTMLTextAreaElement).value;
      this.save(600);
    });
    document.addEventListener('click', () => { document.getElementById('menu')!.hidden = true; });
  }

  // ── Loading and saving ────────────────────────────────────────────────────

  /** Loads the stored judgements of the current track. */
  async load(): Promise<void> {
    this.ready = false;
    this.selected = null;
    this.spanStart = null;
    const id = this.app.scene!.track.meta.id;
    try {
      const res = await fetch(`/api/feedback/${encodeURIComponent(id)}`, { cache: 'no-store' });
      const d = await res.json();
      this.doc = { rating: d.rating ?? null, comment: d.comment ?? '', items: d.items ?? [] };
      this.status(d.updated ? `saved ${String(d.updated).replace('T', ' ')}` : '');
    } catch {
      this.doc = { rating: null, comment: '', items: [] };
      this.status('feedback server not reachable — judgements cannot be saved');
    }
    (this.el['fb-comment'] as HTMLTextAreaElement).value = this.doc.comment;
    this.ready = true;
    this.render();
  }

  /** Saves after `delay` ms (changes in quick succession become one write). */
  private save(delay = 0): void {
    window.clearTimeout(this.saveTimer);
    const id = this.app.scene!.track.meta.id;
    const body = JSON.stringify(this.doc);
    this.status('saving…');
    this.saveTimer = window.setTimeout(() => {
      this.pending = fetch(`/api/feedback/${encodeURIComponent(id)}`, { method: 'PUT', body, headers: { 'Content-Type': 'application/json' } })
        .then(async (res) => {
          if (!res.ok) throw new Error((await res.json()).error ?? `HTTP ${res.status}`);
          this.status('saved');
        })
        .catch((e) => this.status(`NOT saved: ${(e as Error).message}`));
    }, delay);
  }

  private status(text: string): void {
    this.el.saved.textContent = text ? `· ${text}` : '';
  }

  /** After any change: save, sync the lanes, re-render the panel. */
  private changed(): void {
    this.save();
    this.render();
  }

  // ── Actions ───────────────────────────────────────────────────────────────

  /** Marker clicked in the lanes. */
  select(hit: Hit): boolean {
    this.selected = hit;
    this.app.scene!.selected = hit;
    this.renderTarget();
    return true;
  }

  /** Playhead moved: the fits / wrong buttons follow the last event that passed. */
  frame(t: number): void {
    if (this.selected) return;
    const s = this.app.scene!;
    const recent = s.allHits().filter((h) => h.t <= t && t - h.t <= RECENT_S).pop() ?? null;
    if (recent !== this.target) { this.target = recent; this.renderTarget(); }
    if (this.spanStart) this.el['fb-span-hint'].textContent = `marking since ${clock(this.spanStart.t, true)} — press again to end`;
  }

  /** "This fits" / "Wrong" on the selected (or most recent) event; pressing the same verdict again removes it. */
  judge(verdict: 'ok' | 'wrong'): void {
    const hit = this.selected ?? this.target;
    if (!hit || !this.ready) return;
    const old = this.doc.items.findIndex((i) => i.kind === 'event' && i.type === hit.type && Math.abs((i.t ?? -9) - hit.t) < 0.05);
    const same = old >= 0 && this.doc.items[old].verdict === verdict;
    if (old >= 0) this.doc.items.splice(old, 1);
    if (!same) {
      this.doc.items.push({
        id: uid(), kind: 'event', verdict, type: hit.type, t: round(hit.t), salience: round(hit.sal), prob: round(hit.prob),
        threshold: round(this.thresholds()[hit.type] ?? 0.5), model: this.app.run, created: new Date().toISOString(),
      });
    }
    this.selected = null;
    this.app.scene!.selected = null;
    this.changed();
  }

  /** "Something is missing here" at the playhead. */
  addMissing(): void {
    if (!this.ready) return;
    const type = (this.el['fb-type'] as HTMLSelectElement).value;
    this.doc.items.push({ id: uid(), kind: 'missing', type, t: round(this.app.audio.currentTime), model: this.app.run,
      created: new Date().toISOString() });
    this.changed();
  }

  /** Starts / ends a tension span at the playhead. */
  toggleSpan(verdict: 'tension' | 'no_tension'): void {
    if (!this.ready) return;
    const t = this.app.audio.currentTime;
    if (this.spanStart && this.spanStart.verdict === verdict) {
      const [t0, t1] = [Math.min(this.spanStart.t, t), Math.max(this.spanStart.t, t)];
      this.spanStart = null;
      if (t1 - t0 >= 0.3) {
        this.doc.items.push({ id: uid(), kind: 'span', verdict, t0: round(t0), t1: round(t1), model: this.app.run,
          created: new Date().toISOString() });
      }
      this.changed();
    } else {
      this.spanStart = { verdict, t };
      this.render();
    }
  }

  /** Keyboard shortcuts while listening. */
  key(ev: KeyboardEvent): void {
    if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
    if (ev.key === 'p') this.judge('ok');
    else if (ev.key === 'f') this.judge('wrong');
    else if (ev.key === 'm') this.addMissing();
    else if (ev.key === 'Escape') { this.selected = null; this.app.scene!.selected = null; this.renderTarget(); this.app.redraw(); }
  }

  // ── Rendering ─────────────────────────────────────────────────────────────

  /** The line that says which event the fits / wrong buttons act on. */
  private renderTarget(): void {
    const hit = this.selected ?? this.target;
    const dis = !hit;
    (this.el['fb-ok'] as HTMLButtonElement).disabled = dis;
    (this.el['fb-wrong'] as HTMLButtonElement).disabled = dis;
    this.el['fb-what'].textContent = hit
      ? `${this.selected ? 'Selected' : 'Last event'}: ${LABEL[hit.type]} at ${clock(hit.t, true)} · size ${Math.round(hit.sal * 100)} %`
      : 'Click a marker, or just listen: the buttons act on the last event that passed.';
  }

  /** Panel + lanes from the document. */
  private render(): void {
    const s = this.app.scene!;
    s.verdicts = this.doc.items.filter((i) => i.kind === 'event').map((i) => ({ type: i.type!, t: i.t!, verdict: i.verdict as 'ok' | 'wrong' }));
    s.missing = this.doc.items.filter((i) => i.kind === 'missing').map((i) => ({ type: i.type!, t: i.t! }));
    s.spans = this.doc.items.filter((i) => i.kind === 'span').map((i) => ({ t0: i.t0!, t1: i.t1!, verdict: i.verdict as 'tension' | 'no_tension' }));
    this.renderTarget();
    document.querySelectorAll<HTMLButtonElement>('[data-rate]').forEach((b) =>
      b.setAttribute('aria-pressed', String(Number(b.dataset.rate) === this.doc.rating)));
    this.el['fb-tension'].setAttribute('aria-pressed', String(this.spanStart?.verdict === 'tension'));
    this.el['fb-notension'].setAttribute('aria-pressed', String(this.spanStart?.verdict === 'no_tension'));
    if (!this.spanStart) this.el['fb-span-hint'].textContent = 'press at the start, press again at the end';
    const list = this.el['fb-list'];
    list.textContent = '';
    const when = (i: Item): number => i.t ?? i.t0 ?? 0;
    for (const item of [...this.doc.items].sort((a, b) => when(a) - when(b))) {
      const li = document.createElement('li');
      li.title = 'Click to jump there · right-click to remove';
      const t = document.createElement('span');
      t.className = 't';
      t.textContent = clock(when(item), true);
      const text = document.createElement('span');
      text.textContent = item.kind === 'span'
        ? `${item.verdict === 'tension' ? 'Tension is building' : 'No tension'} until ${clock(item.t1!, true)}`
        : item.kind === 'missing' ? `Missing: ${LABEL[item.type!]}` : `${item.verdict === 'ok' ? 'Fits' : 'Wrong'}: ${LABEL[item.type!]}`;
      const run = document.createElement('span');
      run.className = 'muted';
      run.textContent = item.model ?? '';
      li.append(t, text, run);
      li.addEventListener('click', () => this.app.seek(when(item)));
      li.addEventListener('contextmenu', (ev) => this.menu(ev, item));
      list.append(li);
    }
    this.app.redraw();
  }

  /** Right-click menu of a judgement: remove it. */
  private menu(ev: MouseEvent, item: Item): void {
    ev.preventDefault();
    const menu = document.getElementById('menu')!;
    menu.textContent = '';
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = 'Remove this judgement';
    b.addEventListener('click', () => {
      this.doc.items = this.doc.items.filter((i) => i.id !== item.id);
      this.changed();
    });
    menu.append(b);
    menu.style.left = `${ev.clientX}px`;
    menu.style.top = `${ev.clientY}px`;
    menu.hidden = false;
  }

  // ── Hooks for the automated page check ────────────────────────────────────

  /** Counts of what is stored (compared before / after a reload). */
  summary(): Record<string, unknown> {
    const n = (k: string, v?: string) => this.doc.items.filter((i) => i.kind === k && (!v || i.verdict === v)).length;
    return { rating: this.doc.rating, comment: this.doc.comment, ok: n('event', 'ok'), wrong: n('event', 'wrong'),
      missing: n('missing'), tension: n('span', 'tension'), noTension: n('span', 'no_tension') };
  }

  /** Makes one judgement of every kind through the same code paths as the buttons, waits for the save. */
  async roundTrip(): Promise<Record<string, unknown>> {
    const hits = this.app.scene!.allHits();
    this.doc = { rating: null, comment: '', items: [] };
    if (hits[0]) { this.select(hits[0]); this.judge('ok'); }
    if (hits[1]) { this.select(hits[1]); this.judge('wrong'); }
    this.app.audio.currentTime = 12;
    this.addMissing();
    this.toggleSpan('tension');
    this.app.audio.currentTime = 20;
    this.toggleSpan('tension');
    this.doc.rating = 4;
    this.doc.comment = 'automated check — ü ✓';
    this.changed();
    await new Promise((r) => setTimeout(r, 50));
    await this.pending;
    return this.summary();
  }

  /** True once the stored judgements are loaded. */
  loaded(): boolean {
    return this.ready;
  }

  /** Removes everything (after the automated check). */
  async clear(): Promise<void> {
    this.doc = { rating: null, comment: '', items: [] };
    this.changed();
    await new Promise((r) => setTimeout(r, 50));
    await this.pending;
  }
}

function uid(): string {
  return Math.random().toString(36).slice(2, 10);
}

function round(x: number): number {
  return Math.round(x * 1000) / 1000;
}

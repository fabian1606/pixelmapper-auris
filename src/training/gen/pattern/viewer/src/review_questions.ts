/**
 * Review mode, excerpt questions: plays one excerpt, takes one answer by key,
 * stores it, moves on. Used by the five-minute session and by the question
 * blocks of the foundation session. No model output is shown before the answer.
 */

import { $, colour, post, RATE, type Item, type QuestionContext } from './review_types';

/** Pause between clip A and clip B of a pair (ms). */
const PAIR_GAP_MS = 600;
/** How long the models' answers stay on screen after an answer in daily mode (ms). */
const REVEAL_MS = 1100;
/** Pause before the next excerpt when nothing is revealed (ms). */
const NEXT_MS = 250;

type Choice = 'yes' | 'yes_big' | 'no' | 'unsure' | 'bad';
/** Answer buttons per layout: [choice, label, key label]. */
const BUTTONS: Record<string, [Choice, string, string][]> = {
  plain: [['no', 'No', 'F'], ['unsure', 'Unsure', 'Space'], ['yes', 'Yes', 'J']],
  pair: [['no', 'A', 'F'], ['unsure', 'Unsure', 'Space'], ['yes', 'B', 'J']],
  light: [['no', 'No', 'F'], ['unsure', 'Unsure', 'Space'], ['yes', 'Yes, a small change', 'J'], ['yes_big', 'Yes, a big change', 'K']],
};

export class QuestionRunner {
  index = 0;
  answered = 0;
  locked = false;
  playing = -1; // clip being played, -1 = stopped
  clips: number[][] = [];
  private startedAt = 0;
  private heardMs = 0;
  private lastTick = 0;
  private replays = 0;
  private active = false;
  private audio = $<HTMLAudioElement>('audio');

  constructor(public items: Item[], private ctx: QuestionContext, private onProgress: (done: number) => void,
    private onDone: () => void) {}

  /** Shows the first item. */
  start(): void {
    this.active = true;
    $('item').hidden = false;
    this.show();
  }

  stop(): void {
    this.active = false;
    this.audio.pause();
    $('item').hidden = true;
  }

  get item(): Item | null {
    return this.items[this.index] ?? null;
  }

  /** Shows item `index` and starts its playback. */
  private show(): void {
    const it = this.items[this.index];
    const layout = it.question === 'salience' ? 'pair' : it.question === 'light' ? 'light' : 'plain';
    this.clips = (layout === 'pair' ? it.clip : [it.clip]) as number[][];
    $('track').textContent = it.genre === 'recording' ? 'One of your recordings' : `Real music · ${it.genre}`;
    $('question').textContent = it.text;
    $('reveal').textContent = '';
    const answers = $('answers');
    answers.className = layout === 'light' ? 'four' : '';
    answers.textContent = '';
    for (const [choice, label, key] of BUTTONS[layout]) {
      const b = document.createElement('button');
      b.type = 'button';
      b.dataset.answer = choice;
      b.innerHTML = `<span class="lab">${label}</span> <kbd>${key}</kbd>`;
      b.addEventListener('click', () => void this.answer(choice));
      answers.append(b);
    }
    const box = $('strips');
    box.textContent = '';
    this.clips.forEach((_, i) => {
      const c = document.createElement('canvas');
      c.dataset.clip = String(i);
      c.title = 'Click to replay';
      c.addEventListener('click', () => this.replay());
      box.append(c);
    });
    this.replays = 0;
    this.heardMs = 0;
    this.locked = false;
    this.startedAt = performance.now();
    if (!this.audio.src.endsWith(it.audio)) this.audio.src = it.audio;
    this.play(0);
  }

  /** Plays clip `i` from its start. */
  private play(i: number): void {
    this.playing = i;
    const go = (): void => {
      this.audio.playbackRate = RATE;
      this.audio.currentTime = this.clips[i][0];
      void this.audio.play().catch((e) => { $('error').textContent = `Audio cannot play: ${e.message}`; });
    };
    if (this.audio.readyState >= 1) go();
    else this.audio.addEventListener('loadedmetadata', go, { once: true });
  }

  replay(): void {
    if (this.locked || !this.active) return;
    this.replays += 1;
    this.play(0);
  }

  /** Key handling; returns true when the key was used. */
  key(ev: KeyboardEvent): boolean {
    if (!this.active) return false;
    const k = ev.key.toLowerCase();
    const it = this.item;
    if (k === 'j') void this.answer('yes');
    else if (k === 'k' && it?.question === 'light') void this.answer('yes_big');
    else if (k === 'f') void this.answer('no');
    else if (ev.code === 'Space') void this.answer('unsure');
    else if (k === 'b') void this.answer('bad');
    else if (k === 'r') this.replay();
    else return false;
    return true;
  }

  /** Animation frame: stops a clip at its end, chains A -> B, counts listening time, draws. */
  frame(now: number): void {
    if (!this.active) return;
    if (this.playing >= 0 && !this.audio.paused) {
      this.heardMs += now - this.lastTick;
      if (this.audio.currentTime >= this.clips[this.playing][1]) {
        this.audio.pause();
        const next = this.playing + 1;
        this.playing = -1;
        if (next < this.clips.length) window.setTimeout(() => { if (this.playing === -1 && !this.locked && this.active) this.play(next); }, PAIR_GAP_MS);
      }
    }
    this.lastTick = now;
    this.draw();
  }

  /** Draws the excerpt strips: loudness outline, the mark, the playhead. Never any model output. */
  private draw(): void {
    const it = this.item;
    if (!it) return;
    document.querySelectorAll<HTMLCanvasElement>('#strips canvas').forEach((canvas) => {
      const i = Number(canvas.dataset.clip);
      const [t0, t1] = this.clips[i];
      const dpr = window.devicePixelRatio || 1;
      const w = canvas.clientWidth;
      const h = 64;
      if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
      const ctx = canvas.getContext('2d')!;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = colour('bg');
      ctx.fillRect(0, 0, w, h);
      const x = (t: number): number => ((t - t0) / (t1 - t0)) * w;
      const m = it.mark;
      const moment = this.clips.length > 1 ? (i === 0 ? m.a! : m.b!) : m.t;
      // The mark: a span (tension, fill bar) or a moment.
      ctx.fillStyle = colour('faint');
      if (moment === undefined) ctx.fillRect(x(m.t0!), 0, x(m.t1!) - x(m.t0!), h);
      const env = (this.clips.length > 1 ? (it.envelope as number[][])[i] : it.envelope as number[]) ?? [];
      ctx.fillStyle = colour('level');
      env.forEach((v, k) => ctx.fillRect((k / env.length) * w, h - (v / 100) * (h - 8), w / env.length + 0.5, (v / 100) * (h - 8)));
      ctx.fillStyle = colour('text');
      if (moment !== undefined) {
        ctx.fillRect(Math.round(x(moment)) - 1, 0, 3, h);
        ctx.beginPath();
        ctx.moveTo(x(moment) - 7, 0);
        ctx.lineTo(x(moment) + 7, 0);
        ctx.lineTo(x(moment), 9);
        ctx.fill();
      }
      ctx.font = '600 12px system-ui, sans-serif';
      if (this.clips.length > 1) ctx.fillText(i === 0 ? 'A' : 'B', 8, 16);
      if (this.playing === i) {
        ctx.fillStyle = colour('tension');
        ctx.fillRect(Math.round(x(this.audio.currentTime)), 0, 2, h);
      }
    });
  }

  /** Stores the answer, (daily mode) shows what the models said, moves on. */
  async answer(choice: Choice): Promise<void> {
    const it = this.item;
    if (this.locked || !this.active || !it) return;
    this.locked = true;
    const pair = it.question === 'salience';
    if (pair && choice === 'yes_big') { this.locked = false; return; }
    const value = pair ? ({ no: 'a', yes: 'b', unsure: 'unsure', bad: 'bad' } as Record<string, string>)[choice] : choice;
    document.querySelector(`#answers button[data-answer="${choice}"]`)?.classList.add('picked');
    this.audio.pause();
    this.playing = -1;
    const record = {
      item: it.item, session: this.ctx.session, n: it.n, track: it.track, genre: it.genre, question: it.question, mark: it.mark,
      clip: it.clip, answer: value, response_ms: Math.round(performance.now() - this.startedAt), replays: this.replays,
      heard_ms: Math.round(this.heardMs), reason: it.reason, p: it.p, best: this.ctx.best, votes: it.votes, split: it.split ?? null,
      block: it.block ?? null,
      thresholds: Object.fromEntries(Object.entries(this.ctx.thresholds).map(([r, t]) => [r, t[it.question] ?? null])),
    };
    try {
      await post('/api/review/answer', record);
    } catch (e) {
      $('error').textContent = `Answer NOT saved: ${(e as Error).message}`;
      this.locked = false;
      return;
    }
    this.answered += 1;
    this.onProgress(this.index + 1);
    // Only now, and only in the daily mode: what the model versions said here.
    if (this.ctx.reveal) $('reveal').textContent = 'Models: ' + Object.entries(it.votes).map(([r, v]) => `${r} ${v.answer.toUpperCase()}`).join(' · ');
    window.setTimeout(() => {
      this.index += 1;
      if (this.index < this.items.length) this.show();
      else { this.stop(); this.onDone(); }
    }, this.ctx.reveal ? REVEAL_MS : NEXT_MS);
  }
}

/**
 * The bar / beat display above the lanes: bar number, one box per beat of the
 * bar with the current one lit, and the tempo.
 */

import { beatAt, type Beat } from './beats';

export class BeatStrip {
  private bar: HTMLElement;
  private bpm: HTMLElement;
  private row: HTMLElement;
  private cells: HTMLElement[] = [];

  constructor(box: HTMLElement) {
    box.innerHTML = '<span class="barno"></span><span class="beats"></span><span class="bpm"></span>';
    this.bar = box.querySelector('.barno')!;
    this.row = box.querySelector('.beats')!;
    this.bpm = box.querySelector('.bpm')!;
  }

  /** Shows the position at time t. */
  show(beats: Beat[], t: number): void {
    const p = beatAt(beats, t);
    const n = p?.meter ?? 4;
    if (this.cells.length !== n) {
      this.row.textContent = '';
      this.cells = Array.from({ length: n }, (_, i) => {
        const c = document.createElement('span');
        c.textContent = String(i + 1);
        this.row.append(c);
        return c;
      });
    }
    this.bar.textContent = p ? `Bar ${p.bar}` : 'Bar –';
    this.bpm.textContent = p ? `${Math.round(60 / p.len)} BPM` : 'no beat';
    this.cells.forEach((c, i) => {
      const on = !!p && i + 1 === p.inBar;
      // Bright on the beat, then fading towards the next one.
      c.style.setProperty('--on', on ? String(Math.max(0.35, 1 - (p!.since / p!.len) * 0.75)) : '0');
      c.classList.toggle('one', i === 0);
    });
  }
}

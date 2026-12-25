/**
 * Sensitivity panel: per event type a show/hide box and one slider. The
 * slider moves the detector's threshold (right = more events); the page
 * re-decodes the events in the browser.
 */

import type { App } from './app';
import { EVENT_INFO } from './scene';

/** Rows of the panel: the event types plus the fade detector. */
const ROWS = [...EVENT_INFO.map((e) => ({ id: e.type as string, label: e.label })), { id: 'fade', label: 'Fading out' }];
const THR_MAX = 0.95;
const THR_MIN = 0.05;

export class Controls {
  thresholds: Record<string, number> = {};
  visible: Record<string, boolean> = {};
  private counts = new Map<string, HTMLElement>();
  private sliders = new Map<string, HTMLInputElement>();
  private note: HTMLElement;

  constructor(private app: App, box: HTMLElement) {
    box.innerHTML = '<h3>Sensitivity</h3><div class="scale"><span>fewer events</span><span>more events</span></div>';
    for (const r of ROWS) {
      this.visible[r.id] = true;
      const row = document.createElement('label');
      row.className = 'row';
      const show = document.createElement('input');
      show.type = 'checkbox';
      show.checked = true;
      show.title = `Show ${r.label}`;
      const dot = document.createElement('span');
      dot.style.cssText = `width:10px;height:10px;border-radius:2px;background:var(--${r.id})`;
      const name = document.createElement('span');
      name.textContent = r.label;
      const slider = document.createElement('input');
      slider.type = 'range';
      slider.min = '0';
      slider.max = '100';
      slider.dataset.type = r.id;
      this.sliders.set(r.id, slider);
      const count = document.createElement('span');
      count.className = 'count';
      this.counts.set(r.id, count);
      show.addEventListener('change', () => { this.visible[r.id] = show.checked; this.apply(); });
      slider.addEventListener('input', () => {
        this.thresholds[r.id] = THR_MAX - (Number(slider.value) / 100) * (THR_MAX - THR_MIN);
        this.apply();
      });
      slider.addEventListener('dblclick', () => {
        this.thresholds[r.id] = this.defaults()[r.id] ?? 0.5;
        slider.value = this.position(r.id);
        this.apply();
      });
      row.append(show, dot, name, slider, count);
      box.append(row);
    }
    this.note = document.createElement('p');
    this.note.className = 'muted';
    this.note.style.margin = '8px 0 0';
    box.append(this.note);
    this.loadRun();
  }

  /** Default thresholds of the run on screen. */
  private defaults(): Record<string, number> {
    return this.app.index.runs.find((r) => r.name === this.app.run)?.thresholds ?? {};
  }

  /** Slider position 0..100 of a type's current threshold. */
  private position(id: string): string {
    return String(Math.round(((THR_MAX - (this.thresholds[id] ?? 0.5)) / (THR_MAX - THR_MIN)) * 100));
  }

  /** Takes over the default thresholds of the run on screen (start, or the user switched the run). */
  loadRun(): void {
    this.thresholds = { ...this.defaults() };
    for (const [id, slider] of this.sliders) slider.value = this.position(id);
    const source = this.app.index.runs.find((r) => r.name === this.app.run)?.thresholdsSource;
    this.note.textContent = source === 'thresholds_real.json'
      ? 'Start values: chosen on real songs. Double-click a slider to reset it.'
      : source ? 'Start values: best setting on generated tracks. Double-click a slider to reset it.'
        : 'Start values: 50 % for every type (not tuned). Double-click a slider to reset it.';
  }

  /** Pushes thresholds and visibility into the scene, re-decodes and redraws. */
  apply(): void {
    const s = this.app.scene;
    if (!s) return;
    s.thresholds = this.thresholds;
    Object.assign(s.visible, this.visible);
    s.decode();
    for (const r of ROWS) {
      const n = r.id === 'fade' ? s.fade.length : s.hits[r.id].length;
      this.counts.get(r.id)!.textContent = String(n);
    }
    this.app.redraw();
  }
}

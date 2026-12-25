/**
 * Live strip: what the model "says" at the playhead. Tension is a bar that
 * grows (its point is anticipation); every behaviour change flashes its tile
 * when the playhead crosses it, brighter for bigger changes.
 */

import type { App } from './app';
import { EVENT_INFO } from './scene';

export class LiveStrip {
  private bar: HTMLElement;
  private value: HTMLElement;
  private glows = new Map<string, HTMLElement>();
  private last = 0;

  constructor(private app: App, box: HTMLElement) {
    box.textContent = '';
    const tension = document.createElement('div');
    tension.className = 'tile tension';
    tension.innerHTML = '<span class="bar"></span><span class="label"><b>Tension</b></span><span class="big"></span>';
    this.bar = tension.querySelector('.bar')!;
    this.value = tension.querySelector('.big')!;
    box.append(tension);
    for (const e of EVENT_INFO) {
      const tile = document.createElement('div');
      tile.className = 'tile';
      tile.style.setProperty('--c', `var(--${e.type})`);
      tile.innerHTML = `<span class="glow"></span><span class="label">${e.label}</span>`;
      tile.title = e.hint;
      this.glows.set(e.type, tile.querySelector('.glow')!);
      box.append(tile);
    }
  }

  /** Forgets the playhead position (new track or seek). */
  reset(t: number): void {
    this.last = t;
  }

  /** Updates the strip for playhead time t. */
  frame(t: number): void {
    const s = this.app.scene;
    if (!s) return;
    const ten = s.value('tension', t);
    this.bar.style.width = `${Math.round(ten * 100)}%`;
    this.bar.style.boxShadow = ten > 0.3 ? `0 0 ${Math.round(ten * 24)}px var(--tension)` : 'none';
    this.value.textContent = `${Math.round(ten * 100)} %`;
    // Flash events crossed since the last frame (not after jumps).
    if (t > this.last && t - this.last < 0.5) {
      for (const e of EVENT_INFO) {
        if (!s.visible[e.type]) continue;
        const hit = s.hits[e.type].find((h) => h.t > this.last && h.t <= t);
        if (hit) this.flash(e.type, 0.35 + 0.65 * hit.sal);
      }
    }
    this.last = t;
  }

  /** Lights a tile up and lets it fade. */
  private flash(type: string, strength: number): void {
    const g = this.glows.get(type);
    if (!g) return;
    g.style.transition = 'none';
    g.style.opacity = String(strength);
    void g.offsetWidth; // restart the transition
    g.style.transition = 'opacity 0.7s ease-out';
    g.style.opacity = '0';
  }
}

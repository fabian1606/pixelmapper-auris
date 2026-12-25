/**
 * The panels around the lanes: live strip, sensitivity sliders, feedback.
 * The main page talks to them only through `Extras`.
 */

import type { App } from './app';
import { Controls } from './controls';
import { Feedback } from './feedback';
import { LiveStrip } from './live';
import type { Hit } from './types';

/** Hooks the main page calls into the panels. */
export interface Extras {
  /** Current thresholds (kept across tracks, reset when the run changes). */
  thresholds(): Record<string, number>;
  /** Which event types are shown. */
  visible(): Record<string, boolean>;
  /** The user picked another model run: its default thresholds apply. */
  runChanged(): void;
  /** A new track was loaded into `app.scene`. */
  trackChanged(): Promise<void>;
  /** Called every animation frame while playing, and after a seek. */
  frame(t: number): void;
  /** A model marker was clicked; return true when the click was handled. */
  select(hit: Hit): boolean;
  /** Unhandled key press. */
  key(ev: KeyboardEvent): void;
  /** Hooks for the automated page check. */
  test: Feedback;
}

/** Mounts the panels. */
export function mountExtras(app: App): Extras {
  const live = new LiveStrip(app, document.getElementById('live')!);
  const controls = new Controls(app, document.getElementById('controls')!);
  const feedback = new Feedback(app, document.getElementById('feedback')!, () => controls.thresholds);
  return {
    thresholds: () => controls.thresholds,
    visible: () => controls.visible,
    runChanged: () => controls.loadRun(),
    trackChanged: async () => {
      controls.apply();
      live.reset(0);
      live.frame(0);
      await feedback.load();
    },
    frame: (t) => { live.frame(t); feedback.frame(t); },
    select: (hit) => feedback.select(hit),
    key: (ev) => feedback.key(ev),
    test: feedback,
  };
}

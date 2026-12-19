import type { Hologram } from '@trainloss/viz';

/** A model that can animate out what an edit removed. */
export interface Leaving {
  update(delta: number): boolean;
  dispose(): void;
}

/**
 * Holds the model an edit replaced until the next build says what the edit removed, then
 * keeps it on screen while those parts shrink away and disposes it. When no build follows,
 * because the view closed, the held model is disposed on the next tick.
 */
export class Replaced<T extends Leaving> {
  private held: { model: T; timer: ReturnType<typeof setTimeout> } | null = null;
  private readonly leaving = new Map<T, () => void>();

  hold(model: T): void {
    this.held = { model, timer: setTimeout(() => this.take()?.dispose(), 0) };
  }

  /** The model the last build replaced, if it is still held. */
  take(): T | null {
    const held = this.held;
    this.held = null;
    if (!held) return null;
    clearTimeout(held.timer);
    return held.model;
  }

  /**
   * Animates out a replaced model. `leaves` is false when the edit removed nothing, and
   * the model goes at once.
   */
  retire(scene: Hologram, model: T, leaves: boolean): void {
    if (!leaves) {
      model.dispose();
      scene.requestRender();
      return;
    }
    const finish = () => {
      if (!this.leaving.delete(model)) return;
      stop();
      model.dispose();
      scene.requestRender();
    };
    this.leaving.set(model, finish);
    const stop = scene.animate((delta) => {
      if (model.update(delta)) return true;
      // After this frame is drawn, so the last of it goes with the next one.
      queueMicrotask(finish);
      return false;
    });
  }

  /** Disposes every model still held or leaving. */
  clear(): void {
    this.take()?.dispose();
    for (const finish of [...this.leaving.values()]) finish();
  }
}

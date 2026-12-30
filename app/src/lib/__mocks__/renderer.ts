/** Stands in for the WebGL renderer in component tests (jsdom has no canvas).
 * Keeps what the last frame drew, so a test can see what the operator would. */

import type { Ring } from "./../viewport";

export interface DrawnRings {
  rings: Ring[];
  color: number[];
}

/** Set to make the renderer fail to start, or to start again. */
export const broken = { reason: null as string | null };
let current: TileRenderer | undefined;

/** The system gives back a context it had taken away. */
export function restoreContext() {
  current?.restart();
}

let lastFrame: DrawnRings[] = [];

export function drawnRings(): DrawnRings[] {
  return lastFrame;
}

export class TileRenderer {
  onTileLoaded = () => {};
  onRestart: (error: string | null) => void = () => {};
  constructor() {
    if (broken.reason) throw broken.reason;
    current = this;
  }
  restart() {
    this.onRestart(broken.reason);
  }
  draw() {
    lastFrame = [];
  }
  drawRings(rings: Ring[], color: number[]) {
    lastFrame.push({ rings, color });
  }
  drawStrokes() {}
  dropOutdated() {}
  dispose() {}
}

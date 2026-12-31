/** Stands in for the WebGL renderer in component tests (jsdom has no canvas).
 * Keeps what the last frame drew, so a test can see what the operator would. */

import type { StrokeSegment, Tint } from "./../renderer";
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
let lastTint: Tint | undefined;
let lastStrokes: StrokeSegment[] = [];

export function drawnTint(): Tint | undefined {
  return lastTint;
}

export function drawnStrokes(): StrokeSegment[] {
  return lastStrokes;
}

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
  draw(_tiles: unknown, _width: number, _height: number, tint: Tint) {
    lastFrame = [];
    lastTint = tint;
    lastStrokes = [];
  }
  drawRings(rings: Ring[], color: number[]) {
    lastFrame.push({ rings, color });
  }
  drawStrokes(segments: StrokeSegment[]) {
    lastStrokes.push(...segments);
  }
  dropOutdated() {}
  dispose() {}
}

/** Stands in for the WebGL renderer in component tests (jsdom has no canvas).
 * Keeps what the last frame drew, so a test can see what the operator would. */

import type { Ring } from "./../viewport";

export interface DrawnRings {
  rings: Ring[];
  color: number[];
}

let lastFrame: DrawnRings[] = [];

export function drawnRings(): DrawnRings[] {
  return lastFrame;
}

export class TileRenderer {
  onTileLoaded = () => {};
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

import { describe, expect, it, vi } from "vitest";
import { watchPixelRatio } from "./pixelratio";

/** A window on a display whose ratio changes with moveTo(). */
function fakeWindow(ratio: number) {
  const queries: { ratio: number; target: EventTarget }[] = [];
  return {
    devicePixelRatio: ratio,
    matchMedia(query: string) {
      const target = new EventTarget();
      queries.push({ ratio: Number(/^\(resolution: (.+)dppx\)$/.exec(query)![1]), target });
      return target as MediaQueryList;
    },
    moveTo(next: number) {
      const before = this.devicePixelRatio;
      this.devicePixelRatio = next;
      // A query changes when it stops or starts matching, not otherwise.
      for (const q of [...queries]) {
        if ((q.ratio === before) !== (q.ratio === next)) q.target.dispatchEvent(new Event("change"));
      }
    },
  };
}

describe("watchPixelRatio", () => {
  it("reports every move between displays, also back and forth", () => {
    const win = fakeWindow(2);
    const changed = vi.fn();
    watchPixelRatio(win, changed);
    win.moveTo(1);
    expect(changed).toHaveBeenCalledTimes(1);
    win.moveTo(1.5);
    expect(changed).toHaveBeenCalledTimes(2);
    win.moveTo(2);
    expect(changed).toHaveBeenCalledTimes(3);
  });

  it("is silent once stopped", () => {
    const win = fakeWindow(2);
    const changed = vi.fn();
    const stop = watchPixelRatio(win, changed);
    win.moveTo(1);
    stop();
    win.moveTo(2);
    expect(changed).toHaveBeenCalledTimes(1);
  });
});

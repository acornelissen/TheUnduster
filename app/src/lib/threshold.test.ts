import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ThresholdSaver, type ThresholdSave } from "./threshold";

const at = (index: number, threshold: number): ThresholdSave => ({
  index,
  threshold,
  minArea: 0,
  generation: 4,
});

beforeEach(() => void vi.useFakeTimers());
afterEach(() => void vi.useRealTimers());

function saver() {
  const save = vi.fn(async (_save: ThresholdSave) => {});
  return { save, thresholds: new ThresholdSaver(save) };
}

describe("ThresholdSaver", () => {
  it("writes only the value a drag ends on", async () => {
    const { save, thresholds } = saver();
    thresholds.schedule(at(0, 0.4));
    await vi.advanceTimersByTimeAsync(200);
    thresholds.schedule(at(0, 0.6));
    await vi.advanceTimersByTimeAsync(299);
    expect(save).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(1);
    expect(save.mock.calls).toEqual([[at(0, 0.6)]]);
  });

  it("flushes exactly what was scheduled, generation included, and only once", async () => {
    const { save, thresholds } = saver();
    thresholds.schedule(at(2, 0.7));
    await thresholds.flush();
    expect(save.mock.calls).toEqual([[{ index: 2, threshold: 0.7, minArea: 0, generation: 4 }]]);
    await vi.advanceTimersByTimeAsync(1000);
    await thresholds.flush();
    expect(save).toHaveBeenCalledTimes(1);
  });

  it("waits for a write that is already under way", async () => {
    let finish = () => {};
    const thresholds = new ThresholdSaver(() => new Promise((resolve) => (finish = resolve)));
    thresholds.schedule(at(0, 0.4));
    await vi.advanceTimersByTimeAsync(300);
    let flushed = false;
    const flush = thresholds.flush().then(() => (flushed = true));
    await vi.advanceTimersByTimeAsync(0);
    expect(flushed).toBe(false);
    finish();
    await flush;
    expect(flushed).toBe(true);
  });

  it("does not lose one frame's value when the next frame's slider moves", async () => {
    const { save, thresholds } = saver();
    thresholds.schedule(at(0, 0.4));
    thresholds.schedule(at(1, 0.8));
    await vi.advanceTimersByTimeAsync(300);
    expect(save.mock.calls).toEqual([[at(0, 0.4)], [at(1, 0.8)]]);
  });

  it("keeps a value that could not be written and tries it again", async () => {
    const { save, thresholds } = saver();
    save.mockRejectedValueOnce("disk full");
    thresholds.schedule(at(0, 0.4));
    await expect(thresholds.flush()).rejects.toBe("disk full");
    await thresholds.flush();
    expect(save.mock.calls).toEqual([[at(0, 0.4)], [at(0, 0.4)]]);
  });
});

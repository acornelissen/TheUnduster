import { describe, expect, it } from "vitest";
import { describeHeld, nextUnseen } from "./review";

describe("nextUnseen", () => {
  it("goes on from the frame on screen and round to the start", () => {
    const held = { 1: false, 4: true, 6: false };
    expect(nextUnseen(held, 0)).toBe(1);
    expect(nextUnseen(held, 1)).toBe(6);
    expect(nextUnseen(held, 6)).toBe(1);
  });

  it("ends when everything has been seen", () => {
    expect(nextUnseen({ 1: true }, 0)).toBeNull();
    expect(nextUnseen({ 1: false }, 1)).toBe(1);
  });
});

describe("describeHeld", () => {
  it("counts what is left to look at", () => {
    expect(describeHeld({ 1: false, 2: false })).toContain("2 frames were not exported");
    expect(describeHeld({ 1: true, 2: false })).toContain("1 frame was not exported");
    expect(describeHeld({ 1: true, 2: true })).toContain("seen all");
  });
});

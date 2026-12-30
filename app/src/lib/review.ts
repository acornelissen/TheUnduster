/** Frames whose cleaned version an export held back until somebody looks at it: frame
 * index to whether it has been looked at since. */
export type HeldFrames = Record<number, boolean>;

/** The next frame to look at, going round from `current`; null once all have
 * been seen. */
export function nextUnseen(held: HeldFrames, current: number): number | null {
  const unseen = Object.keys(held)
    .map(Number)
    .filter((index) => !held[index]);
  return unseen.find((index) => index > current) ?? unseen[0] ?? null;
}

export function describeHeld(held: HeldFrames): string {
  const all = Object.values(held);
  const unseen = all.filter((seen) => !seen).length;
  if (unseen === 0) return all.length === 1 ? "You have seen this frame cleaned." : "You have seen all of these frames cleaned.";
  return unseen === 1
    ? "1 frame was not exported: you have not seen it cleaned yet."
    : `${unseen} frames were not exported: you have not seen them cleaned yet.`;
}

/** Said when the export of a single scan is held back. */
export const HELD_SCAN =
  "Not saved yet: you have not seen this version before. It is on screen now; press space to compare it with the scan.";

/** Frames whose heal an export held back until somebody looks at it: frame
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
  if (unseen === 0) return all.length === 1 ? "You have seen this heal." : "You have seen all of these heals.";
  return unseen === 1
    ? "1 frame was not exported: nobody has looked at its heal yet."
    : `${unseen} frames were not exported: nobody has looked at their heals yet.`;
}

/** Said when the export of a single scan is held back. */
export const HELD_SCAN =
  "Not saved yet: you haven't seen this heal before. It's on screen now; press space to compare it with the scan.";

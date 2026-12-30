/** Where a frame is on its way from the scan to a checked export. The panel
 * beside the picture and the filmstrip both go by this, so that they cannot
 * disagree on what a frame needs next. */

import type { FrameInfo, JobKind } from "./ipc";
import { jobByFrame, type JobStates } from "./jobstate";
import { countMarks } from "./marks";

export type Stage =
  /** Not on screen yet. */
  | "opening"
  /** Nobody has looked for dust, or it could not be done. */
  | "look"
  | "unread"
  | "looking"
  | "clean"
  /** Cleaned before, but the marks have changed since. */
  | "again"
  | "cleaning"
  /** Cleaned, or nothing to clean: somebody has to say it is right. */
  | "check"
  | "empty"
  | "checked";

export interface StageInput {
  onScreen: boolean;
  looking: boolean;
  cleaning: boolean;
  /** There is a cleaned version, and it goes by the marks as they are now. */
  cleaned: boolean;
  /** There is one from other marks. */
  outdated: boolean;
  /** Null while nobody has looked. */
  marks: number | null;
  painted: boolean;
  checked: boolean;
  error?: string;
}

export function stageOf(now: StageInput): Stage {
  if (!now.onScreen) return "opening";
  if (now.cleaning) return "cleaning";
  if (now.cleaned) return now.checked ? "checked" : "check";
  // Before "looking": what is painted can be cleaned without a detector.
  if (now.painted) return now.outdated ? "again" : "clean";
  if (now.looking) return "looking";
  if (now.marks === null) return now.error ? "unread" : "look";
  if (now.marks > 0) return now.outdated ? "again" : "clean";
  return now.checked ? "checked" : "empty";
}

/** Whether a frame can be checked off: there is a result to agree with. */
export function canCheck(stage: Stage): boolean {
  return stage === "check" || stage === "empty" || stage === "checked";
}

/** One line for the operator: how the frame is doing, and what to do. */
export function describeStage(stage: Stage, marks: number | null): string {
  switch (stage) {
    case "opening":
      return "Opening.";
    case "look":
      return "Not searched for dust yet.";
    case "unread":
      return "This frame could not be searched for dust.";
    case "looking":
      return "Looking for dust.";
    case "clean":
      return marks ? `${countMarks(marks)} to clean.` : "Ready to clean what you painted.";
    case "again":
      return "The marks have changed since this was cleaned.";
    case "cleaning":
      return "Cleaning. You can go on looking around.";
    case "check":
      return "Cleaned. Does it look right?";
    case "empty":
      return "No marks to clean. Does it look right?";
    case "checked":
      return "Checked.";
  }
}

export function isChecked(frame: Pick<FrameInfo, "approved" | "look_again">): boolean {
  return frame.approved && !frame.look_again;
}

/** The next frame to work on, going round from `current`; null when every
 * other one is checked. */
export function nextUnchecked(
  frames: Pick<FrameInfo, "approved" | "look_again">[],
  current: number,
): number | null {
  for (let step = 1; step < frames.length; step++) {
    const index = (current + step) % frames.length;
    if (!isChecked(frames[index])) return index;
  }
  return null;
}

export interface FrameState {
  text: string;
  tone: "done" | "todo" | "busy" | "quiet" | "problem";
}

const BUSY: Partial<Record<JobKind, { running: string; queued: string }>> = {
  heal: { running: "Cleaning", queued: "Waiting to be cleaned" },
  export: { running: "Exporting", queued: "Waiting to export" },
};

/** What the filmstrip says under a frame. `cleaned`: from its marks as they
 * are now. */
export function frameState(
  frame: FrameInfo,
  jobs: JobStates,
  cleaned: boolean,
  scanning: boolean,
): FrameState {
  const job = jobByFrame(jobs)[frame.index];
  const busy = job && BUSY[job.kind];
  if (busy) return { text: busy[job.state], tone: "busy" };
  if (frame.approved && frame.look_again) return { text: "Check again", tone: "todo" };
  if (frame.approved) return { text: frame.exported ? "Exported" : "Checked", tone: "done" };
  if (cleaned) return { text: "Ready to check", tone: "todo" };
  if (frame.error) return { text: "Not readable", tone: "problem" };
  if (frame.defect_count === null) {
    return scanning
      ? { text: "Looking for dust", tone: "quiet" }
      : { text: "Not searched", tone: "quiet" };
  }
  return {
    text: frame.defect_count === 0 ? "No marks" : countMarks(frame.defect_count),
    tone: "quiet",
  };
}

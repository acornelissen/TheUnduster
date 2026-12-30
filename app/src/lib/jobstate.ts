/** Pure derivations over App.svelte's `jobStates` map -- the current-frame
 * job status, queued count, and export-running checks the status bar and
 * activity flags read. App wires these into `$derived`; kept here (like
 * queue.ts's composition) so their edge cases -- prefetch exclusion,
 * running-vs-queued, several jobs on one frame -- have direct test coverage
 * without mounting Svelte. */

import type { JobId, JobKind } from "./ipc";

export interface JobState extends JobId {
  state: "queued" | "running";
}

/** Every live job by `jobKey`. A frame can have several at once: exporting
 * right after healing queues both. */
export type JobStates = Record<string, JobState>;

export function jobKey(job: JobId): string {
  return `${job.generation}:${job.kind}:${job.index}`;
}

/** Most telling first, for a frame that can only show one of its jobs. */
const WAITING_ORDER: JobKind[] = ["heal", "export", "detect", "prefetch"];

/** The one job each frame's badge shows: the running one, else the waiting
 * one that matters most. */
export function jobByFrame(jobStates: JobStates): Record<number, JobState> {
  const rank = (job: JobState) =>
    job.state === "running" ? -1 : WAITING_ORDER.indexOf(job.kind);
  const shown: Record<number, JobState> = {};
  for (const job of Object.values(jobStates)) {
    const other = shown[job.index];
    if (!other || rank(job) < rank(other)) shown[job.index] = job;
  }
  return shown;
}

/** The kind of the job RUNNING at `index`, or null when nothing is running
 * there (queued-only counts as not running). Backs
 * `rollDetecting`/`rollHealing`: `index` is the frame on screen now, so a
 * frame the operator navigated away from correctly reports null. */
export function runningKindAt(jobStates: JobStates, index: number): JobKind | null {
  const running = Object.values(jobStates).find(
    (job) => job.index === index && job.state === "running",
  );
  return running?.kind ?? null;
}

/** Count of jobs across all frames and states, EXCLUDING prefetch: routine
 * neighbor warm-ups fire on every navigation, and counting them would keep
 * the status line churning while the operator is just browsing. */
export function countQueuedJobs(jobStates: JobStates): number {
  return Object.values(jobStates).filter((j) => j.kind !== "prefetch").length;
}

/** True only while an export job is actually RUNNING (not merely queued) --
 * so a live heal in a mixed batch narrates itself instead of the activity
 * slot showing a bare "exporting" for an export that hasn't started. */
export function isExportRunning(jobStates: JobStates): boolean {
  return Object.values(jobStates).some((j) => j.kind === "export" && j.state === "running");
}

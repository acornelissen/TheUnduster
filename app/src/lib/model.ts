/** The downloadable models, as the backend's `model_status` reports them. */

import type { HealingEngine } from "./ipc";

export const DUST_DETECTOR = "film-dust";

/** One row of the backend's asset table. */
export type ModelAsset = {
  id: string;
  /** "dust detector" or "cleaning model". */
  name: string;
  size: number;
  licence: string;
  licence_url: string;
  attribution: string;
} & (
  | { state: "missing" | "ready" }
  | { state: "downloading"; received: number; total: number }
  | { state: "damaged" | "failed"; reason: string }
);

export interface ModelReport {
  assets: ModelAsset[];
  /** What the loaded detector runs on, null without a detector. */
  detector: { name: "CoreML" | "CPU"; summary: string; fallback_reason: string | null } | null;
  healing: HealingEngine;
}

/** What a model is for, by asset id. */
export const MODEL_USE: Record<string, string> = {
  [DUST_DETECTOR]:
    "Looks for dust, hairs and scratches. It only suggests marks: look them over before you clean, because it misses some and takes some details of the picture for dust.",
  lama: "Fills in the picture under larger marks. Without it only tiny specks are repaired well.",
};

/** Progress events name an asset and nothing else changes with them, so they
 * are written into the last report. They also put a download on screen that
 * the report was too early for. */
export function downloadProgressed(
  report: ModelReport,
  id: string,
  received: number,
  total: number,
): ModelReport {
  const assets = report.assets.map((asset) =>
    asset.id === id ? { ...asset, state: "downloading" as const, received, total } : asset,
  );
  return { ...report, assets };
}

export function megabytes(bytes: number): number {
  return Math.round(bytes / (1024 * 1024));
}

/** "82 / 198 MB (41%)" */
export function downloadText(received: number, total: number): string {
  if (received >= total) return "checking the file";
  const percent = Math.floor((received / total) * 100);
  return `${Math.floor(received / (1024 * 1024))} / ${megabytes(total)} MB (${percent}%)`;
}

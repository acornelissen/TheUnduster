import { describe, expect, it } from "vitest";
import {
  downloadEnded,
  downloadStarted,
  installedReported,
  modelStatusOf,
  type ModelState,
} from "./model";

const missing: ModelState = { installed: "missing", download: null };

describe("model download state", () => {
  it("can be retried after an error or a cancel", () => {
    const failed = installedReported(downloadEnded(downloadStarted(missing)), "missing");
    expect(modelStatusOf(failed)).toBe("missing");
    expect(modelStatusOf(downloadStarted(failed))).toBe("downloading");
  });

  it("shows what is installed as soon as the download ends", () => {
    expect(modelStatusOf(downloadEnded(downloadStarted(missing)))).toBe("missing");
  });

  it("keeps a retry on screen when the status asked for before it arrives late", () => {
    const retried = downloadStarted(downloadEnded(downloadStarted(missing)));
    const late = installedReported(retried, "available");
    expect(modelStatusOf(late)).toBe("downloading");
    expect(modelStatusOf(downloadEnded(late))).toBe("available");
  });
});

import { describe, expect, it } from "vitest";
import {
  countQueuedJobs,
  isExportRunning,
  jobByFrame,
  jobKey,
  runningKindAt,
  type JobState,
  type JobStates,
} from "./jobstate";

function states(...jobs: [number, JobState["state"], JobState["kind"]][]): JobStates {
  const all = jobs.map(([index, state, kind]) => ({ index, state, kind, generation: 1 }));
  return Object.fromEntries(all.map((job) => [jobKey(job), job]));
}

describe("jobKey", () => {
  it("tells apart jobs that differ in any one part", () => {
    const job = { generation: 1, kind: "heal" as const, index: 2 };
    const others = [
      { ...job, generation: 2 },
      { ...job, kind: "export" as const },
      { ...job, index: 3 },
    ];
    expect(new Set([job, ...others].map(jobKey)).size).toBe(4);
  });
});

describe("jobByFrame", () => {
  it("prefers the running job, whichever came first", () => {
    const heal = [0, "running", "heal"] as const;
    const prefetch = [0, "queued", "prefetch"] as const;
    expect(jobByFrame(states([...heal], [...prefetch]))[0].kind).toBe("heal");
    expect(jobByFrame(states([...prefetch], [...heal]))[0].kind).toBe("heal");
  });

  it("prefers a waiting heal to a waiting prefetch", () => {
    const shown = jobByFrame(states([4, "queued", "prefetch"], [4, "queued", "heal"]));
    expect(shown[4].kind).toBe("heal");
  });

  it("has nothing for a frame without jobs", () => {
    expect(jobByFrame(states([4, "queued", "heal"]))[0]).toBeUndefined();
  });
});

describe("runningKindAt", () => {
  const some = states([0, "running", "detect"], [1, "queued", "heal"], [2, "running", "export"]);

  it("returns the kind of a job running at the index", () => {
    expect(runningKindAt(some, 0)).toBe("detect");
    expect(runningKindAt(some, 2)).toBe("export");
  });

  it("returns null for a merely-queued job", () => {
    expect(runningKindAt(some, 1)).toBeNull();
  });

  it("returns null for an index with no job", () => {
    expect(runningKindAt(some, 5)).toBeNull();
  });
});

describe("countQueuedJobs", () => {
  it("counts jobs of every non-prefetch kind and state", () => {
    const some = states([0, "running", "detect"], [1, "queued", "heal"], [1, "queued", "export"]);
    expect(countQueuedJobs(some)).toBe(3);
  });

  it("excludes prefetch jobs", () => {
    const some = states(
      [0, "running", "detect"],
      [1, "queued", "prefetch"],
      [2, "running", "prefetch"],
    );
    expect(countQueuedJobs(some)).toBe(1);
  });

  it("is zero for an empty map", () => {
    expect(countQueuedJobs({})).toBe(0);
  });
});

describe("isExportRunning", () => {
  it("is true when an export job is running", () => {
    expect(isExportRunning(states([3, "running", "export"]))).toBe(true);
  });

  it("is false for a merely-queued export", () => {
    expect(isExportRunning(states([3, "queued", "export"]))).toBe(false);
  });

  it("is false when only non-export jobs run", () => {
    expect(isExportRunning(states([0, "running", "detect"], [1, "running", "heal"]))).toBe(false);
  });

  it("is false for an empty map", () => {
    expect(isExportRunning({})).toBe(false);
  });
});

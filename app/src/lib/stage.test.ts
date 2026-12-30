import { describe, expect, it } from "vitest";
import { frame } from "../test/backend";
import { canCheck, describeStage, frameState, nextUnchecked, stageOf, type StageInput } from "./stage";

const now = (input: Partial<StageInput>) =>
  stageOf({
    onScreen: true,
    looking: false,
    cleaning: false,
    cleaned: false,
    outdated: false,
    marks: 5,
    painted: false,
    checked: false,
    ...input,
  });

describe("stageOf", () => {
  it("goes from the search to a checked frame", () => {
    expect(now({ onScreen: false })).toBe("opening");
    expect(now({ marks: null })).toBe("look");
    expect(now({ marks: null, looking: true })).toBe("looking");
    expect(now({})).toBe("clean");
    expect(now({ cleaning: true })).toBe("cleaning");
    expect(now({ cleaned: true, outdated: true })).toBe("check");
    expect(now({ cleaned: true, outdated: true, checked: true })).toBe("checked");
  });

  it("asks for cleaning again after the marks changed, also on a checked frame", () => {
    expect(now({ outdated: true })).toBe("again");
    expect(now({ outdated: true, checked: true })).toBe("again");
  });

  it("lets paint be cleaned without a search", () => {
    expect(now({ marks: null, painted: true })).toBe("clean");
    expect(now({ marks: null, painted: true, looking: true })).toBe("clean");
  });

  it("has nothing to clean on a frame without marks", () => {
    expect(now({ marks: 0 })).toBe("empty");
    expect(now({ marks: 0, checked: true })).toBe("checked");
  });

  it("tells a frame that failed from one that waits", () => {
    expect(now({ marks: null, error: "truncated" })).toBe("unread");
  });
});

it("only a result can be checked", () => {
  const stages = ["opening", "look", "unread", "looking", "clean", "again", "cleaning"] as const;
  expect(stages.filter(canCheck)).toEqual([]);
  expect((["check", "empty", "checked"] as const).filter(canCheck)).toHaveLength(3);
});

it("describes what there is to clean", () => {
  expect(describeStage("clean", 1)).toBe("1 mark to clean.");
  expect(describeStage("clean", 11)).toBe("11 marks to clean.");
  expect(describeStage("clean", 0)).toBe("Ready to clean what you painted.");
});

describe("nextUnchecked", () => {
  const done = { approved: true, look_again: false };
  const again = { approved: true, look_again: true };
  const open = { approved: false, look_again: false };

  it("goes round, past checked frames", () => {
    expect(nextUnchecked([open, done, done, open], 0)).toBe(3);
    expect(nextUnchecked([open, done, done], 2)).toBe(0);
    expect(nextUnchecked([done, again, done], 2)).toBe(1);
  });

  it("is null when only this one is left, or none", () => {
    expect(nextUnchecked([done, open, done], 1)).toBeNull();
    expect(nextUnchecked([done], 0)).toBeNull();
  });
});

describe("frameState", () => {
  const text = (over: object, cleaned = false, scanning = false) =>
    frameState(frame(0, over), {}, cleaned, scanning).text;

  it("says how far a frame is", () => {
    expect(text({ defect_count: null })).toBe("Not searched");
    expect(text({ defect_count: null }, false, true)).toBe("Looking for dust");
    expect(text({ defect_count: 3 })).toBe("3 marks");
    expect(text({ defect_count: 0 })).toBe("No marks");
    expect(text({ defect_count: 3 }, true)).toBe("Ready to check");
    expect(text({ defect_count: 3, approved: true }, true)).toBe("Checked");
    expect(text({ defect_count: 3, approved: true, exported: true }, true)).toBe("Exported");
    expect(text({ defect_count: 3, approved: true, look_again: true }, true)).toBe("Check again");
    expect(text({ error: "truncated" })).toBe("Not readable");
  });
});

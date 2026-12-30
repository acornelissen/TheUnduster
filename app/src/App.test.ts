// @vitest-environment jsdom
import { fireEvent, render, screen } from "@testing-library/svelte";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App.svelte";
import { startBackend, type FakeBackend } from "./test/backend";

vi.mock("./lib/renderer");

let backend: FakeBackend;

beforeEach(() => {
  backend = startBackend();
});

/** Opens a roll the way the operator does, up to its first frame on screen. */
async function openRoll() {
  render(App);
  await fireEvent.click(screen.getAllByRole("button", { name: "Open roll" })[0]);
  await screen.findByRole("application");
}

describe("opening a roll", () => {
  it("shows its frames and the first one's image", async () => {
    await openRoll();
    expect(screen.getAllByRole("option").map((o) => o.textContent?.trim())).toEqual([
      "raw0.tif",
      "raw1.tif",
      "raw2.tif",
    ]);
    expect(backend.callsTo("activate_frame")).toEqual([{ index: 0, generation: 7 }]);
    expect(backend.callsTo("scan_roll")).toHaveLength(1);
  });

  it("says why when it fails", async () => {
    backend.on("open_roll", () => Promise.reject("/scans/roll: permission denied"));
    render(App);
    await fireEvent.click(screen.getAllByRole("button", { name: "Open roll" })[0]);
    expect((await screen.findByRole("alert")).textContent).toContain("permission denied");
  });
});

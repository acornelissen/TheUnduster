// @vitest-environment jsdom
import { cleanup, fireEvent, screen } from "@testing-library/svelte";
import { tick } from "svelte";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { broken, restoreContext } from "./lib/__mocks__/renderer";
import { openRoll } from "./test/app";
import { startBackend } from "./test/backend";

vi.mock("./lib/renderer");

beforeEach(startBackend);
afterEach(() => {
  broken.reason = null;
  cleanup();
});

const message = () => screen.queryByText(/The image cannot be shown/)?.textContent;

async function tryAgain() {
  const button = screen.getByRole("button", { name: "Try again" });
  button.focus();
  await fireEvent.click(button);
}

describe("when the graphics fail", () => {
  it("says why after a lost context, and starts again when asked", async () => {
    await openRoll();
    expect(message()).toBeUndefined();
    broken.reason = "no shaders";
    restoreContext();
    await tick();
    expect(message()).toContain("no shaders");
    await tryAgain();
    expect(message()).toContain("no shaders");
    broken.reason = null;
    await tryAgain();
    expect(message()).toBeUndefined();
    expect(document.activeElement).toBe(screen.getByRole("application"));
  });

  it("can also start later when it could not at first", async () => {
    broken.reason = "WebGL2 unavailable";
    await openRoll();
    expect(message()).toContain("WebGL2 unavailable");
    expect(screen.queryByRole("button", { name: "Fit to window" })).toBeNull();
    broken.reason = null;
    await tryAgain();
    expect(message()).toBeUndefined();
    expect(screen.getByRole("button", { name: "Fit to window" })).toBeTruthy();
  });
});

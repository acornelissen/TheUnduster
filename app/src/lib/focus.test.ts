// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { keepFocus, watchKeyboard } from "./focus";

const $ = (id: string) => document.getElementById(id)!;
const observed = () => new Promise((resolve) => setTimeout(resolve, 0));

let stop: () => void;
beforeEach(() => {
  document.body.innerHTML = `
    <button id="fallback"></button>
    <button id="opener" aria-controls="panel"></button>
    <div id="panel" tabindex="0"><button id="row"></button><button id="other"></button></div>
    <button id="alone"></button>`;
  stop = keepFocus(() => [$("fallback")]);
});
afterEach(() => stop());

describe("watchKeyboard", () => {
  const inUse = () => "keyboard" in document.documentElement.dataset;
  const key = (init: KeyboardEventInit) =>
    document.body.dispatchEvent(new KeyboardEvent("keydown", { bubbles: true, ...init }));

  it("says so from the first key until the next click", () => {
    const stopWatching = watchKeyboard();
    expect(inUse()).toBe(false);
    key({ key: "Shift" }); // held for a click
    key({ key: "z", metaKey: true });
    expect(inUse()).toBe(false);
    key({ key: "Tab", shiftKey: true });
    expect(inUse()).toBe(true);
    document.body.dispatchEvent(new MouseEvent("pointerdown", { bubbles: true }));
    expect(inUse()).toBe(false);
    key({ key: "Tab" });
    stopWatching();
    expect(inUse()).toBe(false);
  });
});

describe("keepFocus", () => {
  it("stays near a control that was removed", async () => {
    $("row").focus();
    $("row").remove();
    await observed();
    expect(document.activeElement).toBe($("panel"));
  });

  it("goes back to the button that opens a panel when that closes", async () => {
    $("row").focus();
    $("panel").hidden = true;
    await observed();
    expect(document.activeElement).toBe($("opener"));
  });

  it("falls back when there is nothing near", async () => {
    $("alone").focus();
    ($("alone") as HTMLButtonElement).disabled = true;
    await observed();
    expect(document.activeElement).toBe($("fallback"));
  });

  it("comes back to a control that was only switched off for a moment", async () => {
    const button = $("alone") as HTMLButtonElement;
    button.focus();
    button.disabled = true;
    await observed();
    button.disabled = false;
    await observed();
    expect(document.activeElement).toBe(button);
  });

  it("stays where it went once the operator has pressed a key there", async () => {
    const button = $("alone") as HTMLButtonElement;
    button.focus();
    button.disabled = true;
    await observed();
    $("fallback").dispatchEvent(new KeyboardEvent("keydown", { key: "h", bubbles: true }));
    button.disabled = false;
    await observed();
    expect(document.activeElement).toBe($("fallback"));
  });

  it("does not take the focus from where it went", async () => {
    $("alone").focus();
    $("other").focus();
    $("alone").remove();
    await observed();
    expect(document.activeElement).toBe($("other"));
  });
});

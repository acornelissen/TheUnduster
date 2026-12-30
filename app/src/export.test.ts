// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/svelte";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App.svelte";
import { openRoll, settled } from "./test/app";
import { frame, GENERATION, startBackend, type FakeBackend } from "./test/backend";

vi.mock("./lib/renderer");

let backend: FakeBackend;
beforeEach(() => {
  localStorage.clear();
  backend = startBackend();
  backend.on("enqueue_exports", () => ({ outcome: "queued", queued: 1, skipped: 0 }));
});
afterEach(cleanup);

/** Opens a roll of approved frames with these names. */
async function rollOf(...names: string[]) {
  backend.on("open_roll", ({ dir }) => ({
    dir,
    frames: names.map((file_name, i) => frame(i, { file_name, approved: true })),
    generation: GENERATION,
    notice: null,
    film: "negative",
  }));
  await openRoll();
}

/** Opens one scan and heals it. */
async function healedScan(path: string) {
  render(App);
  backend.on("plugin:dialog|open", () => path);
  await fireEvent.click(screen.getAllByRole("button", { name: "Open scan" })[0]);
  await screen.findByRole("application");
  await backend.emit("tiles-revised", { id: 100, revs: { healed: 1, probs: 0 } });
}

const choice = () => screen.queryByRole<HTMLSelectElement>("combobox", { name: "JPEG scans as" });
const choose = (value: string) => fireEvent.change(choice()!, { target: { value } });

async function exportApproved() {
  const before = backend.callsTo("enqueue_exports").length;
  await fireEvent.click(screen.getByRole("button", { name: "Export approved" }));
  await waitFor(() => expect(backend.callsTo("enqueue_exports")).toHaveLength(before + 1));
  await settled();
  return backend.callsTo("enqueue_exports").at(-1)!;
}

describe("what JPEG scans are exported as", () => {
  it("is only asked when there are any", async () => {
    await rollOf("a.tif", "b.png");
    expect(choice()).toBeNull();
    cleanup();
    await rollOf("a.tif", "b.JPEG");
    expect(choice()).toBeTruthy();
  });

  it("is a TIFF unless the operator says otherwise, and that is remembered", async () => {
    await rollOf("a.jpg");
    expect(choice()!.selectedOptions[0].textContent).toContain("no further loss");
    expect((await exportApproved()).format).toBe("tiff");
    await choose("keep_source");
    expect(choice()!.selectedOptions[0].textContent).toContain("compressed again");
    expect((await exportApproved()).format).toBe("keep_source");
    cleanup();
    await rollOf("b.jpg");
    expect(choice()!.value).toBe("keep_source");
  });

  it("ignores a remembered value it does not know", async () => {
    localStorage.setItem("jpeg-export-format", "webp");
    await rollOf("a.jpg");
    expect(choice()!.value).toBe("tiff");
  });

  it("stays the same for the frames an export held back", async () => {
    await rollOf("a.jpg");
    await choose("png");
    await exportApproved();
    await backend.emit("export-held", { index: 0, generation: GENERATION });
    await choose("tiff");
    await fireEvent.click(screen.getByRole("button", { name: "Export anyway" }));
    await waitFor(() => expect(backend.callsTo("enqueue_exports")).toHaveLength(2));
    expect(backend.callsTo("enqueue_exports")[1].format).toBe("png");
  });

  it("names the file in the save dialog of a single scan", async () => {
    const asked = () => backend.callsTo("plugin:dialog|save").at(-1)!.options;
    const exportScan = async () => {
      await fireEvent.click(screen.getByRole("button", { name: "Export" }));
      await settled();
    };
    await healedScan("/scans/one.jpg");
    await exportScan();
    expect(asked()).toMatchObject({
      defaultPath: "one-healed.tif",
      filters: [{ extensions: ["tif"] }],
    });
    await choose("keep_source");
    await exportScan();
    expect(asked()).toMatchObject({
      defaultPath: "one-healed.jpg",
      filters: [{ extensions: ["jpg"] }],
    });
    cleanup();
    await healedScan("/scans/two.PNG");
    expect(choice()).toBeNull();
    await exportScan();
    expect(asked()).toMatchObject({
      defaultPath: "two-healed.PNG",
      filters: [{ extensions: ["png"] }],
    });
  });
});

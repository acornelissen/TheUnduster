import { afterEach, describe, expect, it, vi } from "vitest";
import { boxQuads, ringQuads, TextureStore, TileRenderer } from "./renderer";
import type { TileRef } from "./viewport";

describe("TextureStore", () => {
  it("evicts least-recently-used past the budget", () => {
    const store = new TextureStore<number>(2500);
    const dropped: number[] = [];
    store.onEvict = (t) => dropped.push(t);
    store.put("a", 1, 1000);
    store.put("b", 2, 1000);
    store.get("a");
    store.put("c", 3, 1000);
    expect(store.get("b")).toBeUndefined();
    expect(store.get("a")).toBe(1);
    expect(dropped).toEqual([2]);
  });
});

describe("TextureStore.drop", () => {
  it("frees matching entries and returns their bytes to the budget", () => {
    const store = new TextureStore<number>(2000);
    const freed: number[] = [];
    store.onEvict = (t) => freed.push(t);
    store.put("old", 1, 1000);
    store.put("keep", 2, 1000);
    store.drop((key) => key === "old");
    expect(freed).toEqual([1]);
    store.put("new", 3, 1000); // fits only if "old" gave its bytes back
    expect(freed).toEqual([1]);
    expect(store.get("keep")).toBe(2);
  });
});

describe("TextureStore.clear", () => {
  it("runs onEvict for every entry and resets usage", () => {
    const store = new TextureStore<number>(10_000);
    const freed: number[] = [];
    store.onEvict = (t) => freed.push(t);
    store.put("a", 1, 1000);
    store.put("b", 2, 1000);
    store.clear();
    expect(freed.sort()).toEqual([1, 2]);
    expect(store.get("a")).toBeUndefined();
    store.put("c", 3, 1000); // usage reset, so no spurious eviction
    expect(store.get("c")).toBe(3);
  });
});

describe("ringQuads", () => {
  const corners = (verts: Float32Array) =>
    [...new Set(Array.from({ length: verts.length / 4 }, (_, i) =>
      `${Math.round(verts[i * 4])},${Math.round(verts[i * 4 + 1])}`,
    ))].sort();

  it("covers a round mark with a square and 2 px more", () => {
    expect(corners(ringQuads([{ x: 50, y: 40, r: 8 }]))).toEqual(["40,30", "40,50", "60,30", "60,50"]);
  });

  it("covers a scratch with a strip along it, whichever way it runs", () => {
    expect(corners(ringQuads([{ x: 50, y: 40, r: 3, arm: [0, 25] }]))).toEqual(
      ["45,10", "45,70", "55,10", "55,70"],
    );
  });
});

describe("boxQuads", () => {
  it("covers a box to its corners and no more", () => {
    const verts = boxQuads([[10, 20, 50, 40]]);
    const points = Array.from({ length: 6 }, (_, i) => [verts[i * 4], verts[i * 4 + 1]].join());
    expect(points).toEqual(["10,20", "50,20", "10,40", "50,20", "50,40", "10,40"]);
  });
});

describe("TileRenderer", () => {
  /** A canvas whose WebGL context accepts every call and can be lost. */
  function fakeCanvas() {
    let lost = false;
    let broken = false;
    let made = 0;
    const calls: string[] = [];
    const gl = new Proxy(
      {},
      {
        get: (_, name: string) => (): unknown => {
          calls.push(name);
          if (name === "isContextLost") return lost;
          if (name === "getProgramParameter" && broken) return false;
          if (name === "getExtension") return { loseContext: () => canvas.lose() };
          return name.startsWith("get") || name.startsWith("create") ? ++made : undefined;
        },
      },
    );
    const canvas = Object.assign(new EventTarget(), {
      getContext: () => gl,
      calls,
      lose() {
        lost = true;
        const event = new Event("webglcontextlost", { cancelable: true });
        canvas.dispatchEvent(event);
        return event.defaultPrevented;
      },
      restore(programsFail = false) {
        lost = false;
        broken = programsFail;
        calls.length = 0;
        canvas.dispatchEvent(new Event("webglcontextrestored"));
      },
      repair() {
        broken = false;
      },
    });
    return canvas;
  }

  const tile = {
    path: "/1/0/0/0",
    probPath: null,
    corners: [[0, 0], [2, 0], [0, 2], [2, 2]] as TileRef["corners"],
    width: 2,
    height: 2,
  };
  const count = (calls: string[], name: string) => calls.filter((c) => c === name).length;

  afterEach(() => vi.unstubAllGlobals());

  function setup() {
    const fetched = vi.fn(async () => new Response(new Uint8Array(2 * 2 * 4)));
    vi.stubGlobal("fetch", fetched);
    const canvas = fakeCanvas();
    const renderer = new TileRenderer(canvas as unknown as HTMLCanvasElement);
    const draw = () => renderer.draw([tile], 100, 100, { enabled: false, threshold: 0.5 });
    /** Draws until the tile has arrived. */
    const load = async () => {
      const loaded = new Promise<void>((resolve) => (renderer.onTileLoaded = resolve));
      draw();
      await loaded;
      await Promise.resolve();
    };
    return { canvas, renderer, fetched, draw, load };
  }

  it("rebuilds everything after a lost context and loads its tiles again", async () => {
    const { canvas, renderer, fetched, draw, load } = setup();
    await load();
    canvas.calls.length = 0;
    draw();
    expect(count(canvas.calls, "drawArrays")).toBe(1);

    expect(canvas.lose()).toBe(true); // without preventDefault it stays lost
    canvas.calls.length = 0;
    draw();
    expect(count(canvas.calls, "drawArrays")).toBe(0);

    const redraw = vi.fn();
    renderer.onTileLoaded = redraw;
    canvas.restore();
    expect(count(canvas.calls, "linkProgram")).toBe(3);
    expect(redraw).toHaveBeenCalled();
    await load();
    expect(fetched).toHaveBeenCalledTimes(2);
    canvas.calls.length = 0;
    draw();
    expect(count(canvas.calls, "drawArrays")).toBe(1);
  });

  it("tints only inside the marks it is given", async () => {
    const { canvas, renderer, load } = setup();
    await load();
    const drawn = (within?: { x: number; y: number; r: number }[]) => {
      canvas.calls.length = 0;
      renderer.draw([tile], 100, 100, { enabled: true, threshold: 0.5, within });
      return ["drawArrays", "stencilFunc"].map((name) => count(canvas.calls, name));
    };
    expect(drawn()).toEqual([1, 0]); // everywhere
    expect(drawn([])).toEqual([1, 0]); // plain, there is nothing to tint
    expect(drawn([{ x: 1, y: 1, r: 1 }])).toEqual([3, 2]); // plain, marks, tinted
  });

  it("tints everywhere but in the areas that are kept", async () => {
    const { canvas, renderer, load } = setup();
    await load();
    const drawn = (enabled: boolean, except: [number, number, number, number][]) => {
      canvas.calls.length = 0;
      renderer.draw([tile], 100, 100, { enabled, threshold: 0.5, except });
      return ["drawArrays", "stencilFunc"].map((name) => count(canvas.calls, name));
    };
    expect(drawn(true, [])).toEqual([1, 0]);
    expect(drawn(true, [[0, 0, 1, 1]])).toEqual([3, 2]); // plain, areas, tinted
    expect(drawn(false, [[0, 0, 1, 1]])).toEqual([1, 0]); // no tint to keep out
  });

  it("does not keep a tile that arrives while the context is lost", async () => {
    const { canvas, fetched, draw, load } = setup();
    draw();
    canvas.lose();
    await new Promise((resolve) => setTimeout(resolve));
    canvas.restore();
    await load();
    expect(fetched).toHaveBeenCalledTimes(2);
  });

  it("says so when it cannot go on, draws nothing, and can be asked again", async () => {
    const { canvas, renderer, draw, load } = setup();
    await load();
    const onRestart = vi.fn();
    renderer.onRestart = onRestart;
    canvas.lose();
    canvas.restore(true);
    expect(onRestart).toHaveBeenLastCalledWith(expect.stringContaining("Error"));
    draw();
    expect(count(canvas.calls, "clear")).toBe(0);

    canvas.repair();
    renderer.restart();
    expect(onRestart).toHaveBeenLastCalledWith(null);
    draw();
    expect(count(canvas.calls, "clear")).toBe(1);
  });

  it("lets go of the context for good when disposed", () => {
    const { canvas, renderer } = setup();
    renderer.dispose(); // loses the context, on purpose
    canvas.restore();
    expect(count(canvas.calls, "linkProgram")).toBe(0);
  });
});

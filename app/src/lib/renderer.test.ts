import { describe, expect, it } from "vitest";
import { TextureStore } from "./renderer";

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

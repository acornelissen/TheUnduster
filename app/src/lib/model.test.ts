import { describe, expect, it } from "vitest";
import { downloadProgressed, downloadText, type ModelAsset } from "./model";

const MB = 1024 * 1024;

function asset(id: string): ModelAsset {
  return {
    id,
    name: id,
    size: 200 * MB,
    licence: "MIT",
    licence_url: "",
    attribution: "",
    state: "missing",
  };
}

describe("a download", () => {
  it("moves on the one model it is about", () => {
    const report = { assets: [asset("a"), asset("b")], detector: null, healing: "lama" as const };
    const { assets } = downloadProgressed(report, "b", 5, 10);
    expect(assets[0]).toEqual(asset("a"));
    expect(assets[1]).toMatchObject({ id: "b", state: "downloading", received: 5, total: 10 });
  });

  it("is told in whole megabytes", () => {
    expect(downloadText(0, 198 * MB)).toBe("0 / 198 MB (0%)");
    expect(downloadText(82 * MB, 198 * MB)).toBe("82 / 198 MB (41%)");
  });

  it("is not over when the last byte is in", () => {
    expect(downloadText(198 * MB, 198 * MB)).toBe("checking the file");
  });
});

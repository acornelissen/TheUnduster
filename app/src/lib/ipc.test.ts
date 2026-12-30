import { describe, expect, it, vi } from "vitest";
import { ipc } from "./ipc";
import ipcSource from "./ipc.ts?raw";
import buildRs from "../../src-tauri/build.rs?raw";
import capability from "../../src-tauri/capabilities/default.json";

const invoked = vi.hoisted(() => [] as { cmd: string; args: string[] }[]);
vi.mock("@tauri-apps/api/core", () => ({
  invoke: (cmd: string, args: object = {}) => {
    invoked.push({ cmd, args: Object.keys(args).sort() });
    return Promise.resolve();
  },
}));

const rust = Object.values(
  import.meta.glob<string>("../../src-tauri/src/*.rs", {
    query: "?raw",
    import: "default",
    eager: true,
  }),
).map((source) => source.split("#[cfg(test)]\nmod tests")[0]);
const libRs = rust.find((source) => source.includes("generate_handler!["))!;

function registeredCommands(): string[] {
  const list = libRs.match(/generate_handler!\[([^\]]*)\]/)![1];
  return list
    .split(",")
    .map((path) => path.trim().split("::").pop()!)
    .filter((name) => name !== "");
}

/** The arguments the webview has to send: all but the ones Tauri fills in. */
function rustArguments(command: string): string[] {
  const start = new RegExp(
    `#\\[tauri::command(?:\\(async\\))?\\]\\s*(?:pub(?:\\(crate\\))? )?(?:async )?fn ${command}(?:<[^>]*>)?\\(`,
  );
  const source = rust.find((text) => start.test(text));
  if (!source) throw new Error(`no source for command ${command}`);
  const rest = source.slice(source.search(start)).replace(start, "");
  const args: string[] = [""];
  let depth = 0;
  for (const c of rest) {
    if (c === ")" && depth === 0) break;
    if ("<([".includes(c)) depth++;
    if (">)]".includes(c)) depth--;
    if (c === "," && depth === 0) args.push("");
    else args[args.length - 1] += c;
  }
  return args
    .map((arg) => arg.trim())
    .filter((arg) => arg !== "" && !/State<|AppHandle/.test(arg))
    .map((arg) => arg.split(":")[0].replace(/_(\w)/g, (_, c: string) => c.toUpperCase()))
    .sort();
}

describe("ipc", () => {
  // Any argument will do, but a filter's fields are sent one by one.
  const args = Array(6).fill({ threshold: 0.5, minArea: 0 });
  for (const send of Object.values(ipc)) {
    (send as (...args: unknown[]) => unknown)(...args);
  }

  it("covers exactly the commands lib.rs registers", () => {
    const wrapped = invoked.map((call) => call.cmd);
    expect(new Set(wrapped).size).toBe(wrapped.length);
    expect(wrapped.sort()).toEqual(registeredCommands().sort());
  });

  it.each(invoked)("$cmd gets the arguments its Rust function takes", ({ cmd, args }) => {
    expect(args).toEqual(rustArguments(cmd));
  });

  // A command left out of either file compiles, and fails when it is called.
  it("may call every registered command, and nothing it does not use", () => {
    const manifest = buildRs.match(/COMMANDS: &\[&str\] = &\[([^\]]*)\]/)![1];
    const listed = [...manifest.matchAll(/"(\w+)"/g)].map((match) => match[1]);
    expect(listed.sort()).toEqual(registeredCommands().sort());

    const own = registeredCommands().map((name) => `allow-${name.replaceAll("_", "-")}`);
    const borrowed = [
      "core:event:allow-listen",
      "core:event:allow-unlisten",
      // What the dialog plugin's open, save and confirm call.
      "dialog:allow-open",
      "dialog:allow-save",
      "dialog:allow-message",
    ];
    expect([...capability.permissions].sort()).toEqual([...own, ...borrowed].sort());
    expect(capability.windows).toEqual(["main"]);
  });

  it("types every event the Rust side emits, and no other", () => {
    const emitted = rust.flatMap((source) =>
      [...source.matchAll(/\.emit\(\s*"([a-z-]+)"/g)].map((match) => match[1]),
    );
    const events = ipcSource.match(/interface AppEvents \{([^]*?)\n\}/)![1];
    const typed = [...events.matchAll(/^ {2}"?([a-z-]+)"?:/gm)].map((match) => match[1]);
    expect(typed.sort()).toEqual([...new Set(emitted)].sort());
  });

  it("is the only way to the Rust side", () => {
    const sources = import.meta.glob<string>("../**/*.{ts,svelte}", {
      query: "?raw",
      import: "default",
      eager: true,
    });
    const bypassing = Object.entries(sources)
      .filter(([path]) => path !== "./ipc.ts" && !path.includes("test"))
      .filter(([, source]) => /\b(invoke|listen)\b.*from "@tauri-apps/.test(source))
      .map(([path]) => path);
    expect(bypassing).toEqual([]);
  });
});

// Writes public/third-party-notices.html, the page behind Help > Third-Party
// Notices: what the app contains of other people's work, and on what terms.
//
//   npm run notices             writes the page
//   npm run notices -- --check  fails when the page is not what it would write
//
// Run it after changing a dependency. The texts of what no package manager
// knows about are in notices/texts, copied from the projects themselves.

import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { build } from "vite";

const app = dirname(import.meta.dirname);
const page = join(app, "public/third-party-notices.html");

/** The release whose LICENSE and ThirdPartyNotices.txt are in notices/texts. */
const ONNX_RUNTIME = "1.31.0";

const text = (name) => readFileSync(join(app, "notices/texts", name), "utf8");

const escape = (s) =>
  s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");

/** A licence text that opens on a click. */
function terms(title, body) {
  const lines = body.replaceAll("\r", "").replace(/[ \t]+$/gm, "").replace(/^\n+|\n+$/g, "");
  return `<details>\n<summary>${escape(title)}</summary>\n<pre>${escape(lines)}</pre>\n</details>`;
}

function rustCrates() {
  const json = execFileSync(
    "cargo-about",
    [
      ...["generate", "--format", "json", "--locked", "--fail"],
      // Only what the crates themselves contain, so that the result does not
      // depend on what a server answers.
      "--offline",
      ...["--config", join(app, "notices/about.toml")],
      ...["--manifest-path", join(app, "src-tauri/Cargo.toml")],
    ],
    { encoding: "utf8", maxBuffer: 1 << 28, stdio: ["ignore", "pipe", "inherit"] },
  );
  return JSON.parse(json);
}

/** The folder a crate was unpacked to. */
function sources(about, name) {
  return dirname(about.crates.find(({ package: p }) => p.name === name).package.manifest_path);
}

function rustSection(about) {
  const byName = (a, b) => (a < b ? -1 : a > b ? 1 : 0);
  return about.licenses
    .map((licence) => {
      // A crate without a licence file gets the standard text, which names
      // nobody. Its authors go in the title then.
      const crates = licence.used_by.map(({ crate }) => {
        const authors = licence.source_path ? [] : crate.authors.map((a) => a.replace(/ *<.*>/, ""));
        return `${crate.name} ${crate.version}${authors.length ? ` by ${authors.join(", ")}` : ""}`;
      });
      return { title: `${crates.sort(byName).join("; ")} (${licence.id})`, text: licence.text };
    })
    .sort((a, b) => byName(a.title + a.text, b.title + b.text))
    .map((entry) => terms(entry.title, entry.text))
    .join("\n");
}

async function scriptSection() {
  const fileName = "licences.json";
  const { output } = await build({
    root: app,
    logLevel: "warn",
    build: { write: false, license: { fileName } },
  });
  const packages = JSON.parse(output.find((file) => file.fileName === fileName).source);
  const missing = packages.filter((p) => !p.text).map((p) => p.name);
  if (missing.length > 0) throw new Error(`no licence text for ${missing.join(", ")}`);
  return packages.map((p) => terms(`${p.name} ${p.version} (${p.identifier})`, p.text)).join("\n");
}

const about = rustCrates();

const ortBinaries = readFileSync(join(sources(about, "ort-sys"), "build/download/dist.tsv"), "utf8");
if (!ortBinaries.includes(`ms@${ONNX_RUNTIME}/aarch64-apple-darwin`)) {
  throw new Error(
    `ort no longer links ONNX Runtime ${ONNX_RUNTIME}: copy LICENSE and ThirdPartyNotices.txt of the new release to notices/texts and change ONNX_RUNTIME here`,
  );
}

const awsLc = sources(about, "aws-lc-sys");

const html = `<!doctype html>
<!-- Written by notices/generate.mjs. Do not edit. -->
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Third-Party Notices</title>
<link rel="stylesheet" href="/third-party-notices.css" />
</head>
<body>
<main>
<h1>Third-Party Notices</h1>
<p>TheUnduster is free software under the GNU General Public License, version 3. It contains or downloads the work of others, listed here with their terms. Choose an entry to read its licence.</p>

<h2>Models</h2>
<p>The app downloads these when you ask for them. They are not part of it.</p>
<h3>film-dust, finds dust and scratches</h3>
<p>By Wojciech Gradkowski and contributors, under the MIT licence. Its model card leaves open on what terms the scans it was trained on may be used. Many of the defects in them come from the FILM-AA dataset, which was published without a licence of its own: D. Ivanova, J. Williamson, P. Henderson, Simulating analogue film damage to analyse and improve artefact restoration on high-resolution scans, Computer Graphics Forum 42(2), 2023, doi:10.1111/cgf.14749.</p>
<p>The app also contains the contrast filter of film-dust, rewritten, and follows the healing method of film-dedust by the same author.</p>
${terms("film-dust (MIT)", text("film-dust-LICENSE.txt"))}
<h3>LaMa, fills large defects</h3>
<p>By Roman Suvorov and others at Samsung Research, converted to ONNX by Carve. Its model card puts it under the Apache License 2.0. It was trained on the photographs of Places2, whose terms limit them to non-commercial research and education.</p>
${terms("LaMa (Apache-2.0)", text("lama-LICENSE.txt"))}

<h2>ONNX Runtime ${ONNX_RUNTIME}</h2>
<p>Runs the models. By Microsoft Corporation, under the MIT licence. It contains the work of many others in turn.</p>
${terms("ONNX Runtime (MIT)", text("onnxruntime-LICENSE.txt"))}
${terms("What ONNX Runtime contains", text("onnxruntime-ThirdPartyNotices.txt"))}

<h2>Window and interface</h2>
${await scriptSection()}

<h2>Rust</h2>
<p>The source code of each crate is on crates.io, under the name and version given here.</p>
${terms("The Rust standard library (MIT or Apache-2.0)", text("rust-LICENSE-MIT.txt"))}
${terms("AWS-LC, in aws-lc-sys (several)", [
  readFileSync(join(awsLc, "LICENSE"), "utf8"),
  readFileSync(join(awsLc, "aws-lc/LICENSE"), "utf8"),
].join("\n\n"))}
${rustSection(about)}
</main>
</body>
</html>
`;

if (process.argv.includes("--check")) {
  if (readFileSync(page, "utf8") !== html) {
    console.error("third-party-notices.html is out of date. Run npm run notices and commit the result.");
    process.exit(1);
  }
  console.log("third-party-notices.html is current");
} else {
  writeFileSync(page, html);
}

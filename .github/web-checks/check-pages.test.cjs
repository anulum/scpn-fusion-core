// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Fusion Core — tests of the accessibility check

// Run the check on small sites. Usage: node --test check-pages.test.cjs, next to the installed packages.

const assert = require("node:assert/strict");
const { spawnSync } = require("node:child_process");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { test } = require("node:test");

const GOOD = '<!DOCTYPE html><html lang="en"><head><title>Page</title></head><body><main><h1>Page</h1></main></body></html>';
const BAD = GOOD.replace("<h1>Page</h1>", '<h1>Page</h1><p style="color:#aaa;background:#fff">faint</p>');

// Write a site, run the check on it and return its status and output.
function check(files, ...generated) {
  return run(__dirname, files, ...generated);
}

// The same with the check of another folder.
function run(folder, files, ...generated) {
  const site = fs.mkdtempSync(path.join(os.tmpdir(), "site-"));
  try {
    for (const [name, text] of Object.entries(files)) {
      fs.mkdirSync(path.dirname(path.join(site, name)), { recursive: true });
      fs.writeFileSync(path.join(site, name), text);
    }
    const { status, stdout } = spawnSync(process.execPath, [path.join(folder, "check-pages.cjs"), site, ...generated], { encoding: "utf8" });
    return { status, stdout };
  } finally {
    fs.rmSync(site, { recursive: true });
  }
}

test("a site without a finding passes", () => {
  assert.deepEqual(check({ "index.html": GOOD, "deep/er/page.html": GOOD }), { status: 0, stdout: "2 pages, 0 not read, 0 findings, 0 places that axe could not judge\n" });
});

test("a finding on any page is named and refused", () => {
  const { status, stdout } = check({ "index.html": GOOD, "deep/page.html": BAD });
  assert.equal(status, 1);
  assert.match(stdout, /^deep\/page\.html: color-contrast: /);
  assert.match(stdout, /2 pages, 0 not read, 1 findings, 0 places that axe could not judge\n$/);
});

test("a sign that axe cannot judge is counted, not refused", () => {
  const { status, stdout } = check({ "index.html": GOOD.replace("</main>", "<p>≥</p></main>") });
  assert.deepEqual({ status, stdout }, { status: 0, stdout: "1 pages, 0 not read, 0 findings, 1 places that axe could not judge\n" });
});

test("a link smaller than 24 pixels beside another one is refused", () => {
  const link = '<a href="#x" style="display:inline-block;width:12px;height:12px" aria-label="x"></a>';
  const { status, stdout } = check({ "index.html": GOOD.replace("</main>", `<div id="x">${link}${link}</div></main>`) });
  assert.equal(status, 1);
  assert.match(stdout, /^index\.html: target-size: /);
});

test("a page that does not end its work in time is named and refused, the others are read", () => {
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), "check-"));
  try {
    const settings = JSON.parse(fs.readFileSync(path.join(__dirname, "pa11y.json"), "utf8"));
    fs.writeFileSync(path.join(folder, "pa11y.json"), JSON.stringify({ ...settings, timeout: 15000 }));
    fs.copyFileSync(path.join(__dirname, "check-pages.cjs"), path.join(folder, "check-pages.cjs"));
    fs.symlinkSync(path.join(__dirname, "node_modules"), path.join(folder, "node_modules"));
    const busy = GOOD.replace("</main>", "<script>while (true) {}</script></main>");
    const { status, stdout } = run(folder, { "busy.html": busy, "index.html": GOOD });
    assert.equal(status, 1);
    assert.match(stdout, /^busy\.html: not read: /);
    assert.match(stdout, /2 pages, 1 not read, 0 findings, 0 places that axe could not judge\n$/);
  } finally {
    fs.rmSync(folder, { recursive: true });
  }
});

test("the pages of a generator are left out", () => {
  assert.equal(check({ "index.html": GOOD, "rust/page.html": BAD }, "rust").status, 0);
});

test("a site without a page is refused", () => {
  assert.equal(check({ "rust/page.html": GOOD }, "rust").status, 1);
});

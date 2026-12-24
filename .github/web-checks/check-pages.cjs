// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Fusion Core — accessibility check of the built pages

// Check the pages of a built site against WCAG 2.2 AA with axe, all in one browser.
// Usage: node check-pages.cjs <site> [<folder with pages of a generator>...]
// PUPPETEER_EXECUTABLE_PATH names the browser. The status is 1 when a page has a finding, when a page
// could not be read within the limit of pa11y.json, or when no page is there.
// Places that axe cannot judge, such as a mathematical sign or the end of a long code line outside its scrolled
// block, are counted apart.

const fs = require("node:fs");
const http = require("node:http");
const path = require("node:path");

const PAGES_AT_ONCE = 4;
const TYPES = { ".css": "text/css", ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".svg": "image/svg+xml" };

const [site, ...generated] = process.argv.slice(2);
if (!site) {
  console.error("usage: node check-pages.cjs <site> [<folder with pages of a generator>...]");
  process.exit(2);
}
const root = path.resolve(site);
const options = JSON.parse(fs.readFileSync(path.join(__dirname, "pa11y.json"), "utf8"));
const pages = fs
  .readdirSync(root, { recursive: true })
  .map((name) => name.split(path.sep).join("/"))
  .filter((name) => name.endsWith(".html") && !generated.includes(name.split("/")[0]))
  .sort();

const server = http.createServer((request, response) => {
  const file = path.join(root, decodeURIComponent(new URL(request.url, "http://localhost").pathname));
  if (!file.startsWith(root + path.sep) || !fs.existsSync(file) || !fs.statSync(file).isFile()) {
    response.writeHead(404).end();
    return;
  }
  response.writeHead(200, { "Content-Type": TYPES[path.extname(file)] ?? "application/octet-stream" });
  fs.createReadStream(file).pipe(response);
});

async function main() {
  const pa11y = require("pa11y");
  const puppeteer = require("puppeteer");
  await new Promise((ready) => server.listen(0, "127.0.0.1", ready));
  const address = `http://127.0.0.1:${server.address().port}/`;
  const browser = await puppeteer.launch({ protocolTimeout: options.timeout });
  const waiting = [...pages];
  let findings = 0;
  let undecided = 0;
  let unread = 0;
  const work = async () => {
    for (let page = waiting.shift(); page; page = waiting.shift()) {
      let issues;
      try {
        ({ issues } = await pa11y(address + encodeURI(page), { ...options, browser }));
      } catch (error) {
        unread += 1;
        console.log(`${page}: not read: ${error.message}`);
        continue;
      }
      const found = issues.filter((issue) => !issue.runnerExtras.needsFurtherReview);
      findings += found.length;
      undecided += issues.length - found.length;
      for (const issue of found) {
        console.log(`${page}: ${issue.code}: ${issue.message}\n    ${issue.selector}\n    ${issue.context}`);
      }
    }
  };
  try {
    await Promise.all(Array.from({ length: PAGES_AT_ONCE }, work));
  } finally {
    await browser.close();
    server.close();
  }
  console.log(
    `${pages.length} pages, ${unread} not read, ${findings} findings, ${undecided} places that axe could not judge`,
  );
  return findings + unread === 0 && pages.length > 0 ? 0 : 1;
}

main().then(
  (status) => process.exit(status),
  (error) => {
    console.error(error);
    process.exit(1);
  },
);

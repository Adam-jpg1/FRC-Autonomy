// node tools/inspector/screenshot.js replay.html out.png [hash]
// Renders the replay page headlessly (Playwright/Chromium) for reports.
const { chromium } = require("playwright");
(async () => {
  const [html, png, hash] = process.argv.slice(2);
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1500, height: 900 }, deviceScaleFactor: 2 });
  const errors = [];
  page.on("pageerror", e => errors.push(String(e)));
  await page.goto("file://" + require("path").resolve(html) + (hash || "#cycle=auto"));
  await page.waitForTimeout(1000);
  await page.screenshot({ path: png });
  await browser.close();
  if (errors.length) { console.error("page errors:\n" + errors.join("\n")); process.exit(2); }
  console.log(png);
})();

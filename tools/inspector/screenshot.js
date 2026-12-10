// node tools/inspector/screenshot.js replay.html out.png [hash] [WIDTHxHEIGHT] [scale]
// Renders the replay page headlessly (Playwright/Chromium) for reports.
// Fails (exit 2) on any page error.
const { chromium } = require("playwright");
(async () => {
  const [html, png, hash, size, scale] = process.argv.slice(2);
  const [width, height] = (size || "1366x768").split("x").map(Number);
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: Number(scale || 2) });
  const errors = [];
  page.on("pageerror", e => errors.push(String(e)));
  page.on("console", m => { if (m.type() === "error") errors.push(m.text()); });
  await page.goto("file://" + require("path").resolve(html) + (hash || ""));
  await page.waitForTimeout(600);
  await page.screenshot({ path: png });
  const status = await page.evaluate(() => window.__inspector && window.__inspector.status);
  await browser.close();
  if (errors.length) { console.error("page errors:\n" + errors.join("\n")); process.exit(2); }
  console.log(png, JSON.stringify(status));
})();

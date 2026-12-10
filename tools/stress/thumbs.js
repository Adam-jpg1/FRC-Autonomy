// Render gallery thumbnails from the ACTUAL replay pages in headless Chromium.
// usage: node tools/stress/thumbs.js spec.json   (spec: [{html, png, t}])
const fs = require("fs");
const { chromium } = require("playwright");
(async () => {
  const spec = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  const errors = [];
  page.on("pageerror", e => errors.push(String(e)));
  for (const s of spec) {
    await page.goto("file://" + s.html + "#t=" + Number(s.t).toFixed(2));
    await page.waitForFunction(() => window.__inspector && window.__inspector.status, null, { timeout: 15000 }).catch(() => {});
    await page.waitForTimeout(150);
    await page.screenshot({ path: s.png });
  }
  await browser.close();
  if (errors.length) { console.error("page errors:", errors.slice(0, 5)); process.exit(1); }
})();

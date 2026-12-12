// Capture the actual inspector at normal playback speed after the trial exits.
const { chromium } = require("playwright");
const { resolve, dirname, join } = require("path");
const { pathToFileURL } = require("url");
(async () => {
  const file = resolve(process.argv[2]), dir = dirname(file);
  const browser = await chromium.launch();
  try {
    const size = { width: 1366, height: 768 };
    const page = await browser.newPage({ viewport: size, recordVideo: { dir, size } });
    const errors = [];
    page.on("pageerror", e => errors.push(e));
    await page.goto(pathToFileURL(file).href + "#t=0");
    await page.click("#play");
    await page.waitForFunction(() => {
      const s = window.__inspector.S;
      return !s.playing && s.index === s.snaps.length - 1;
    }, null, { timeout: 100000 });
    const video = page.video();
    await page.close();
    if (errors.length) throw errors[0];
    await video.saveAs(join(dir, "replay.webm"));
    await video.delete();
  } finally {
    await browser.close();
  }
})().catch(e => { console.error(e); process.exitCode = 1; });

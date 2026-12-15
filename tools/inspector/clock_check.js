// Verify the exact generated inspector, including both time domains.
const { chromium } = require("playwright");
const { pathToFileURL } = require("node:url");
const assert = require("node:assert/strict");

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    for (const file of process.argv.slice(2)) {
      await page.goto(pathToFileURL(file).href);
      const clock = page.locator("#clockDomain");
      assert(await clock.isVisible());
      assert.equal(await clock.inputValue(), "Physics time");
      assert.equal(await page.inputValue("#speed"), "1");
      assert.deepEqual(await page.locator("#speed option").evaluateAll(
        options => options.map(o => Number(o.value))), [.25,.5,1,1.5,2,4]);
      await page.click("#layersbtn");
      await page.check('[data-layer="clocks"]');
      await page.click("#layersbtn");
      await page.evaluate(() => window.__inspector.frameAtPhysics(2));
      assert.match(await page.innerText("#clockStats"), /physics 2.00 s .*trial RTF/);
      await clock.selectOption("Host time");
      await page.selectOption("#speed","1.5");
      await page.click("#fwd");
      assert.match(await page.innerText("#clockStats"), /1.5×/);
      console.log("Clock controls verified", file);
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
})().catch(e => { console.error(e); process.exitCode = 1; });

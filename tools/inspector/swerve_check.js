// node tools/inspector/swerve_check.js <refined replay.html> <output.png>
const {chromium} = require("playwright");
const {pathToFileURL} = require("node:url");
const {resolve} = require("node:path");
const assert = require("node:assert/strict");

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({viewport:{width:1280,height:760}});
    const errors = [];
    page.on("pageerror", err=>errors.push(err.message));
    await page.goto(pathToFileURL(resolve(process.argv[2])).href);
    await page.waitForFunction(()=>window.__inspector?.S?.snaps.length);
    await page.click('[data-v="field"]');
    await page.click('#layersbtn');
    for (const key of ["swerve","ages","clocks"]) {
      const cb = page.locator('input[data-layer="'+key+'"]');
      assert.equal(await cb.isChecked(), false);
      await cb.check();
    }
    await page.click("#layersbtn");
    const result = await page.evaluate(()=>{
      const {S, go} = window.__inspector;
      const index = S.snaps.findIndex(s=>s.navigation.collection?.views?.length &&
          Math.abs(s.physics?.speeds?.[1])>.35 && s.physics.last_event);
      if(index<0) return false;
      go(index);
      return S.view==="field" && S.layers.swerve && S.layers.ages && S.layers.clocks;
    });
    assert(result, "expected a real lateral-velocity sample with lifecycle and camera evidence");
    if(process.argv[3]) await page.screenshot({path:process.argv[3]});
    assert.deepEqual(errors, []);
    console.log("Swerve field view and observation layers verified");
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});

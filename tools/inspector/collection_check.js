// node tools/inspector/collection_check.js path/to/line-31
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const {resolve} = require("node:path");
const {pathToFileURL} = require("node:url");
(async () => {
  const dir = resolve(process.argv[2], "pass");
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({viewport:{width:1440,height:850}});
    const errors = [];
    page.on("pageerror", e => {console.error(e.stack);errors.push(e.message)});
    await page.goto(pathToFileURL(resolve(dir,"replay.html")).href);
    const count = await page.evaluate(() => {
      const {S, go} = window.__inspector;
      const i = S.snaps.findIndex(s => s.navigation.collection?.selected?.hits.length>=3 &&
        s.physics?.mode==="PATHFIND" && s.physics?.t>.25);
      if(i<0) return 0;
      go(i);
      return S.snaps[i].navigation.collection.selected.hits.length;
    });
    assert(count>=3);
    await page.click("#layersbtn");
    for(const name of ["intake","areas"]){
      const box=page.locator('[data-layer="'+name+'"]');
      assert(!await box.isChecked());
      await box.check();
    }
    await page.click("#layersbtn");
    await page.screenshot({path:resolve(dir,"collection.png")});
    await page.click("#drawerbtn");
    assert((await page.textContent("#details")).includes("Rolling collection"));
    await page.click("#drawerclose");
    await page.click('[data-v="field"]');
    await page.screenshot({path:resolve(dir,"overhead.png")});
    await page.goto(pathToFileURL(resolve(dir,process.argv[3] || "comparison.html")).href);
    await page.waitForFunction(()=>window.__compare?.L && window.__compare.R);
    await page.click("#fwd");
    await page.waitForFunction(()=>window.__compare.T>=.1);
    await page.screenshot({path:resolve(dir,"pair.png")});
    assert.deepEqual(errors,[]);
    console.log("Verified collection overlays, details and shared time cursor");
  } finally {
    await browser.close();
  }
})().catch(e=>{ console.error(e); process.exitCode=1; });

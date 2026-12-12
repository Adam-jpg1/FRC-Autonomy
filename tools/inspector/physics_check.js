// Run against pickup, crowd and wall trials, and the paired crowd comparison.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const { resolve, join } = require("node:path");
const { pathToFileURL } = require("node:url");
(async () => {
  const dir = resolve(process.argv[2]);
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 850 } });
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    const shot = name => page.screenshot({ path: join(dir, name+".png") });
    const load = (folder, hash, file="replay.html") =>
      page.goto(pathToFileURL(join(dir, folder, file)).href+"#"+hash);
    await load("pickup","t=.5");
    await page.waitForSelector("#orbit");
    assert(await page.evaluate(() => {
      const { S, drawnRoute } = window.__inspector;
      return S.view==="drive" && S.snaps.some(s=>s.physics?.java_path_deg.length>3) &&
        drawnRoute === S.snaps[S.index].navigation.follower?.path;
    }));
    await shot("drive");
    await page.click('[data-v="field"]');
    await shot("field");
    await page.click("#orbit");
    await page.mouse.move(700,380); await page.mouse.down(); await page.mouse.move(850,380); await page.mouse.up();
    await shot("orbit");
    await page.click('[data-v="drive"]');
    for (const [folder, name] of [["pickup","collection"],["crowd","replanning"]]) {
      await load(folder,"t=0");
      const index = await page.evaluate(name => {
        const {S,go}=window.__inspector;
        const i=S.snaps.findIndex(s=>name==="collection"?s.physics?.collected>0:s.navigation.replan_reason && s.physics?.t>.4);
        go(i); return i;
      }, name);
      assert(index>=0);
      await shot(name);
    }
    await load("crowd","view=field&t=2");
    await shot("crowded");
    await load("crowd","view=drive&t=1");
    await shot("defender");
    await load("wall","t=2");
    await shot("wall");
    await load("crowd","","comparison.html");
    await page.waitForFunction(()=>window.__compare?.L && window.__compare.R);
    await page.click("#fwd");
    await page.waitForFunction(()=>window.__compare.T>=.1);
    await shot("comparison");
    await load("wall","","comparison.html");
    await page.waitForFunction(()=>window.__compare?.L && window.__compare.R);
    await shot("wall-comparison");
    await load("perf-off","t=.6");
    assert(await page.evaluate(()=>window.__inspector.S.snaps.every(s=>s.sampled) && !window.__inspector.drawnRoute));
    await load("pickup","t=.6");
    await page.setInputFiles("#clipFile",join(dir,"pickup","replay.webm"));
    await page.waitForFunction(()=>document.querySelector("#cameraClip").readyState>=2);
    assert.deepEqual(errors, []);
  } finally { await browser.close(); }
})().catch(e=>{ console.error(e);process.exitCode=1; });

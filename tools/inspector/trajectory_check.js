// Run on a portable physics comparison with the candidate on the right.
const {chromium} = require("playwright");
const {pathToFileURL} = require("node:url");
const assert = require("node:assert/strict");

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({viewport:{width:1440,height:820}});
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    await page.goto(pathToFileURL(process.argv[2]).href);
    await page.waitForFunction(() => window.__compare.L && window.__compare.R);
    for (const t of [1, 3, 2]) {
      await page.evaluate(time => window.__compare.seek(time), t);
      await page.waitForFunction(time => {
        const {L, R} = window.__compare;
        return [L, R].every(pane => Math.abs(pane.t-time)<0.2);
      }, t, {timeout:5000});
    }
    const right = await (await page.locator("#R").elementHandle()).contentFrame();
    const layers = await right.evaluate(() => {
      const {S} = window.__inspector;
      return S.snaps.some(s=>s.navigation.collection?.density?.length && s.navigation.collection.selected);
    });
    assert(layers, "expected recorded spatial evidence and a selected pass");
    for (const k of ["areas","intake"]) {
      await page.evaluate(k=>document.getElementById("R").contentWindow.postMessage({cmd:"layer",k,on:true},"*"),k);
      await right.waitForFunction(k=>window.__inspector.S.layers[k], k, {timeout:2000});
    }
    await page.evaluate(()=>window.__compare.seek(1));
    await page.waitForFunction(()=>Math.abs(window.__compare.R.t-1)<0.2);
    if (process.argv[3]) await page.screenshot({path:process.argv[3]});
    assert.deepEqual(errors, []);
    console.log("Both inspector clocks, reverse seek, density and intake layers verified");
  } finally { await browser.close(); }
})().catch(e => {console.error(e);process.exitCode=1;});

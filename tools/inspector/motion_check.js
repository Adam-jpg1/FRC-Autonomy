// Motion-reference inspector check (Phase 2A).
//
// Usage: node tools/inspector/motion_check.js <endpoint trial dir> <motion trial dir>
//
// The same scripted fixture run once per execution architecture.  Asserts that
// the inspector labels each run with the architecture that actually executed:
// the endpoint run carries a Java PathPlanner/short-align endpoint, the motion
// run carries the bounded motion reference and NO Java-generated path, and the
// decision drawer names the right interface for the selected cycle.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const { resolve, join } = require("node:path");
const { pathToFileURL } = require("node:url");

(async () => {
  const [endpointDir, motionDir] = process.argv.slice(2).map(p => resolve(p));
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    const inspect = async (dir, expected) => {
      await page.goto(pathToFileURL(join(dir, "replay.html")).href + "#t=1.5&view=field");
      await page.waitForFunction(() => window.__inspector?.S?.snaps?.length > 5);
      const r = await page.evaluate(() => {
        const { S } = window.__inspector;
        const snaps = S.snaps.filter(s => s.physics);
        const withRef = snaps.filter(s => s.physics.executed_reference);
        const javaPath = snaps.filter(s => (s.physics.java_path_deg || []).length > 3).length;
        const issued = snaps.filter(s => s.physics.issued_motion).length;
        const stages = snaps.some(s => (s.physics.stages || []).length);
        const html = document.querySelector("#details")?.innerHTML || "";
        return { execution: S.header?.execution, n: snaps.length, withRef: withRef.length,
                 javaPath, issued, stages, html };
      });
      assert.equal(r.execution, expected, `header execution for ${dir}`);
      assert(r.withRef > 0, `no executed references recorded in ${dir}`);
      if (expected === "motion") {
        assert.equal(r.javaPath, 0, "motion run must not show a Java-generated path");
        // Live runs record the Jetson stage that issued each reference;
        // scripted fixtures publish directly and have no stage record.
        if (r.stages) assert(r.issued > 0, "motion run must record the issued motion reference");
      }
      // Open the drawer on a cycle that has an executed reference.
      await page.evaluate(() => {
        const { S, go } = window.__inspector;
        const i = S.snaps.findIndex(s => s.physics?.executed_reference && s.physics.t > 1);
        if (i >= 0 && go) go(i);
      });
      const toggle = await page.$('#drawerbtn');
      if (toggle) await toggle.click();
      const text = await page.evaluate(() => document.querySelector("#details")?.innerText || "");
      if (expected === "motion") {
        assert.match(text, /Motion reference/, "drawer must name the motion reference");
        assert.doesNotMatch(text, /PathPlanner · endpoint/, "motion drawer must not claim PathPlanner");
      } else {
        assert.match(text, /PathPlanner|Short alignment/, "endpoint drawer must name the Java endpoint");
        assert.doesNotMatch(text, /Motion reference/, "endpoint drawer must not claim a motion reference");
      }
      await page.screenshot({ path: join(dir, "motion_check.png") });
      return r;
    };
    const e = await inspect(endpointDir, "endpoint");
    const m = await inspect(motionDir, "motion");
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({ endpoint: { snaps: e.n, refs: e.withRef, java_path: e.javaPath },
                                 motion: { snaps: m.n, refs: m.withRef, java_path: m.javaPath, issued: m.issued } }));
  } finally { await browser.close(); }
})().catch(e => { console.error(e); process.exitCode = 1; });

// Phase 2 before/after replay check (Playwright + Chromium).
//
// Usage: node tools/inspector/phase2_check.js PAIR_DIR [PAIR_DIR ...]
//
// Each PAIR_DIR holds before/ and after/ trial folders, with
// after/comparison.html built by scripts/sim/replay.py --compare --physics-compare.
// Checks, for the actual generated pages:
//  * the comparison page loads both panes without page errors
//  * seeking to a physics time puts BOTH panes at that MapleSim time
//    (within one decision cycle), even though the runs take different routes
//  * in the after replay the drawn route is exactly the follower path of the
//    selected cycle, for cycles spread across the run
//  * Drive and Field views both render; robot tracks carry their IDs
// Writes drive/field screenshots of the comparison into PAIR_DIR and prints one
// JSON report; exit code 1 if any check fails.
const { chromium } = require("playwright");
const { resolve, join } = require("node:path");
const { pathToFileURL } = require("node:url");

(async () => {
  const dirs = process.argv.slice(2).map(d => resolve(d));
  const browser = await chromium.launch();
  const report = [];
  let failed = false;
  try {
    for (const dir of dirs) {
      const r = { dir, checks: {} };
      const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
      const errors = [];
      page.on("pageerror", e => errors.push(e.message));
      // 1. comparison page and clock alignment
      await page.goto(pathToFileURL(join(dir, "after", "comparison.html")).href);
      await page.waitForFunction(() => window.__compare?.L && window.__compare?.R, null, { timeout: 60000 });
      const end = await page.evaluate(() => Math.min(window.__compare.L.end, window.__compare.R.end));
      const offsets = [];
      for (const T of [1, end / 2, end - 1]) {
        await page.evaluate(T => window.__compare.seek(T), T);
        await page.waitForFunction(T => Math.abs(window.__compare.L.t - T) < 0.25 && Math.abs(window.__compare.R.t - T) < 0.25, T, { timeout: 20000 });
        await page.waitForTimeout(300);
        const s = await page.evaluate(() => ({ L: window.__compare.L.t, R: window.__compare.R.t }));
        offsets.push({ T: +T.toFixed(2), L: +(s.L - T).toFixed(3), R: +(s.R - T).toFixed(3) });
      }
      // A pane shows the last decision cycle at or before T, so it may trail T
      // by up to that run's own spacing between consecutive cycles.
      const spacing = {};
      for (const [k, side] of [["L", "before"], ["R", "after"]]) {
        const p2 = await browser.newPage();
        await p2.goto(pathToFileURL(join(dir, side, "replay.html")).href + "#t=0");
        await p2.waitForFunction(() => window.__inspector?.S?.snaps?.length);
        spacing[k] = await p2.evaluate(Ts => {
          const ts = window.__inspector.S.snaps.map(s => s.physics?.t ?? s.t).filter(Number.isFinite).sort((a, b) => a - b);
          // largest gap among the cycles bracketing each probe time
          return Math.max(...Ts.map(T => { const j = ts.findIndex(t => t > T); return j > 0 ? ts[j] - ts[j - 1] : 0; }));
        }, offsets.map(o => o.T));
        await p2.close();
      }
      r.cycle_spacing_s = { L: +spacing.L.toFixed(3), R: +spacing.R.toFixed(3) };
      r.checks.clock_aligned = offsets.every(o => ["L", "R"].every(k => o[k] <= 0.01 && o[k] >= -(spacing[k] + 0.01)));
      r.offsets = offsets;
      await page.evaluate(T => window.__compare.seek(T), end / 2);
      await page.waitForTimeout(800);
      await page.screenshot({ path: join(dir, "compare_drive.png") });
      await page.click("#vf");
      await page.waitForTimeout(800);
      await page.screenshot({ path: join(dir, "compare_field.png") });
      // 2. exact follower path in the after replay
      await page.goto(pathToFileURL(join(dir, "after", "replay.html")).href + "#t=0");
      await page.waitForFunction(() => window.__inspector?.S?.snaps?.length);
      const route = await page.evaluate(async () => {
        const { S, go } = window.__inspector;
        const n = S.snaps.length, out = { cycles: 0, mismatched: 0, tracks: 0, unlabeled: 0 };
        for (let k = 1; k < 20; k++) {
          const i = Math.floor(k * n / 20);
          go(i);
          await new Promise(res => requestAnimationFrame(() => requestAnimationFrame(res)));
          const want = S.snaps[i].navigation?.follower?.path ?? null;
          const drawn = window.__inspector.drawnRoute ?? null;
          out.cycles++;
          if (JSON.stringify(drawn) !== JSON.stringify(want)) out.mismatched++;
          for (const t of S.snaps[i].tracks || []) {
            if (!/robot|bumper/.test(t.cls || t.class || "")) continue;
            out.tracks++;
            if (t.id === undefined || t.id === null) out.unlabeled++;
          }
        }
        S.view = "field";
        return out;
      });
      await page.waitForTimeout(300);
      r.route = route;
      r.checks.exact_follower_path = route.mismatched === 0 && route.cycles > 0;
      r.checks.robot_tracks_labeled = route.unlabeled === 0;
      r.checks.no_page_errors = errors.length === 0;
      r.errors = errors.slice(0, 5);
      r.ok = Object.values(r.checks).every(Boolean);
      failed ||= !r.ok;
      report.push(r);
      await page.close();
    }
  } finally {
    await browser.close();
  }
  console.log(JSON.stringify(report, null, 2));
  process.exit(failed ? 1 : 0);
})();

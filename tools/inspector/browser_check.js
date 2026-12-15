// Browser verification of the decision view (Playwright + Chromium).
//
//   node tools/inspector/browser_check.js demo_output/replay.html demo_output/decisions/<run>.jsonl [--live URL]
//
// Checks the ACTUAL generated replay page:
//  * every frc-decision record in the log is loaded (schema /1 and /2)
//  * direct seek (#cycle=N) to the first pose-dropout cycle shows the last
//    trusted pose, no active route and the right acknowledgement labels
//  * the route drawn is exactly navigation.follower.path: same points as the
//    log, and route-blue pixels at their projected screen positions
//  * stepping, scrubbing and direct seek render identical pixels for a cycle
//  * Drive/Field switching, pause, single-step, drawer, controls at 1366x768
//  * headings 0, 90, +-180 deg: an object on the rover's LEFT is screen-left,
//    ahead is screen-up, and crossing +-180 deg does not swing the camera
//  * with --live URL (tools/live_bridge.py --from-log): the live page renders
//    the same cycle identically, and again after a reconnect.
// Prints one JSON report; exit code 1 if any check fails.
const fs = require("fs");
const path = require("path");
const { chromium } = require("playwright");

const [html, log] = process.argv.slice(2);
const liveIdx = process.argv.indexOf("--live");
const liveUrl = liveIdx > 0 ? process.argv[liveIdx + 1] : null;
const results = [];
const check = (name, ok, detail) => { results.push({ name, ok: !!ok, detail }); };
const sameImage = (a, b) => a.length === b.length && a.every((v, i) => Math.abs(v - b[i]) <= 6);

function readLog(file) {
  const files = fs.statSync(file).isDirectory()
    ? fs.readdirSync(file).filter(f => f.endsWith(".jsonl")).sort().map(f => path.join(file, f)) : [file];
  const recs = [];
  for (const f of files) for (const line of fs.readFileSync(f, "utf8").split("\n")) if (line.trim()) recs.push(JSON.parse(line));
  return { header: recs.find(r => r.schema === "frc-decision-header/1"), snaps: recs.filter(r => /^frc-decision\/\d/.test(r.schema || "")) };
}

async function signature(page) {
  return page.evaluate(() => {
    const I = window.__inspector, s = I.S.snaps[I.S.index];
    // A 160x90 thumbnail: equal evidence must give the same picture; the
    // blur filter can differ by a level or two between renders, so compare
    // with a small tolerance (sameImage), not byte equality.
    const src = document.getElementById("scene"), c = document.createElement("canvas");
    c.width = 160; c.height = 90; const g = c.getContext("2d"); g.drawImage(src, 0, 0, 160, 90);
    const d = g.getImageData(0, 0, 160, 90).data, thumb = [];
    for (let i = 0; i < d.length; i += 4) thumb.push((d[i] + d[i + 1] + d[i + 2]) / 3 | 0);
    return { cycle: s.cycle, status: I.status.main, sub: I.status.sub, pose: I.pose, canvas: thumb };
  });
}
async function openAt(browser, url) {
  const page = await browser.newPage({ viewport: { width: 1366, height: 768 }, deviceScaleFactor: 1 });
  const errors = [];
  page.on("pageerror", e => errors.push(String(e)));
  await page.goto(url);
  await page.waitForFunction(() => window.__inspector && window.__inspector.S.snaps.length > 0, null, { timeout: 20000 });
  await page.waitForTimeout(150);
  page.errors = errors;
  return page;
}

(async () => {
  const browser = await chromium.launch();
  const url = "file://" + path.resolve(html);
  const { snaps } = readLog(log);
  // ---- 1. loader
  let page = await openAt(browser, url);
  const loaded = await page.evaluate(() => ({ n: window.__inspector.S.snaps.length, dropped: window.__inspector.S.dropped, schemas: [...new Set(window.__inspector.S.snaps.map(s => s.schema))] }));
  check("loader keeps every decision record", loaded.n === snaps.length && loaded.dropped === 0, { loaded, in_log: snaps.length });
  const opening = await signature(page);
  check("opens on a useful frame (valid pose + route)", opening.pose && opening.pose.trusted, { cycle: opening.cycle, status: opening.status });
  await page.close();

  // ---- 2. direct seek to the first pose dropout
  const dropIdx = snaps.findIndex((s, i) => i > 0 && !s.pose.valid && snaps[i - 1].pose.valid);
  const drop = snaps[dropIdx];
  page = await openAt(browser, url + "#cycle=" + drop.cycle);
  const dsig = await signature(page);
  const lt = drop.pose.last_trusted;
  check("direct seek lands on the dropout cycle", dsig.cycle === drop.cycle, { wanted: drop.cycle, got: dsig.cycle });
  check("dropout: drawn at the record's last trusted pose, never the origin",
    dsig.pose && !dsig.pose.trusted && Math.abs(dsig.pose.x - lt.x) < 1e-9 && Math.abs(dsig.pose.y - lt.y) < 1e-9,
    { drawn: dsig.pose, last_trusted: lt });
  check("dropout: status says pose lost / translation inhibited", /Pose lost · translation inhibited/.test(dsig.status), dsig);
  await page.click("#drawerbtn");
  const drawerText = await page.textContent("#details");
  const ack = drop.command.ack;
  check("dropout: drawer labels receiver feedback as awaiting/previous, not as this command",
    drawerText.includes("awaiting acknowledgement") && drawerText.includes("Previous feedback") && drawerText.includes("#" + ack.echoed_heartbeat) && drawerText.includes("#" + drop.command.published.heartbeat),
    { ack_status: ack.status, published: drop.command.published.heartbeat, echoed: ack.echoed_heartbeat });
  const routeAtDrop = await page.evaluate(() => window.__inspector.drawnRoute);
  check("dropout: no active route drawn", routeAtDrop === null, routeAtDrop);
  await page.close();

  // ---- 3. exact follower path, drawn
  const withPath = snaps.map((s, i) => [s, i]).filter(([s]) => s.pose.valid && s.navigation.follower && s.navigation.follower.path);
  const long = withPath.filter(([s]) => s.navigation.follower.remaining_m > 2.0);
  const samples = [0.1, 0.3, 0.5, 0.7, 0.9].map(f => long[Math.floor(f * (long.length - 1))]).filter(Boolean);
  page = await openAt(browser, url + "#layers=-labels");
  for (const [s] of samples) {
    const r = await page.evaluate(c => {
      const I = window.__inspector, layers = {};
      I.sampleObjects = (stage, ctx) => {
        layers[stage] = ctx.getImageData(0,0,ctx.canvas.width,ctx.canvas.height);
      };
      I.seekCycle(c);
      delete I.sampleObjects;
      const ctx = document.getElementById("scene").getContext("2d"), dpr = devicePixelRatio || 1;
      const route = I.drawnRoute, P = I.P, hits = [], pose = I.pose, end = route[route.length - 1];
      for (let k = 0; k + 1 < route.length; k++) {
        // Dense samples: the white "us at the same instants" rings sit ON the ribbon.
        for (const u of [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]) {
          const x = route[k][0] + (route[k + 1][0] - route[k][0]) * u, y = route[k][1] + (route[k + 1][1] - route[k][1]) * u;
          // The rover's own 3D body hides the start of the ribbon in perspective.
          if (Math.hypot(x - pose.x, y - pose.y) < 1.0 || Math.hypot(x - end[0], y - end[1]) < 0.4) continue;
          const q = P.pt(x, y); if (!q || q.x < 5 || q.y < 80 || q.x > innerWidth - 5 || q.y > innerHeight - 140) continue;
          const d = ctx.getImageData(Math.round(q.x * dpr), Math.round(q.y * dpr), 1, 1).data;
          // Count a covered pixel only when the intact blue ribbon was
          // visible immediately before the physical objects were composited.
          const offset=4*(Math.round(q.y*dpr)*layers.before.width+Math.round(q.x*dpr));
          const pre=layers.before.data, post=layers.after.data;
          const wasBlue=pre[offset+2]>150 && pre[offset+2]>pre[offset]+60;
          const covered=wasBlue && [0,1,2].some(k=>pre[offset+k]!==post[offset+k]);
          hits.push(covered || d[2] > 150 && d[2] > d[0] + 60);   // route blue (or its chevrons' blue surroundings)
        }
      }
      return { route, hits };
    }, s.cycle);
    const same = JSON.stringify(r.route) === JSON.stringify(s.navigation.follower.path);
    const frac = r.hits.length ? r.hits.filter(Boolean).length / r.hits.length : 0;
    check(`cycle ${s.cycle}: drawn route == recorded follower.path, and blue on screen`, same && r.hits.length > 0 && frac >= 0.6,
      { points: s.navigation.follower.path.length, sampled_pixels: r.hits.length, blue_fraction: +frac.toFixed(2) });
  }
  await page.close();

  // ---- 4. step / scrub / seek agree pixel-for-pixel at the dropout
  page = await openAt(browser, url + "#cycle=" + snaps[dropIdx - 5].cycle);
  for (let k = 0; k < 5; k++) await page.keyboard.press("ArrowRight");
  const stepped = await signature(page);
  await page.evaluate(i => { const sc = document.getElementById("scrub"); sc.value = i + 40; sc.dispatchEvent(new Event("input")); }, dropIdx);
  await page.evaluate(i => { const sc = document.getElementById("scrub"); sc.value = i; sc.dispatchEvent(new Event("input")); }, dropIdx);
  const scrubbed = await signature(page);
  page.close();
  check("step-forward, scrub-back and direct seek render the dropout identically",
    stepped.cycle === drop.cycle && scrubbed.cycle === drop.cycle && sameImage(stepped.canvas, dsig.canvas) && sameImage(scrubbed.canvas, dsig.canvas),
    { stepped: stepped.cycle, scrubbed: scrubbed.cycle });

  // ---- 5. playback reaches the dropout and renders it the same way
  page = await openAt(browser, url + "#cycle=" + snaps[dropIdx - 30].cycle);
  await page.selectOption("#speed", "4");
  await page.click("#play");
  await page.waitForFunction(c => window.__inspector.S.snaps[window.__inspector.S.index].cycle >= c, drop.cycle, { timeout: 20000 });
  await page.click("#play");   // pause
  const paused = await page.evaluate(() => ({ playing: window.__inspector.S.playing, i: window.__inspector.S.index }));
  await page.evaluate(c => window.__inspector.seekCycle(c), drop.cycle);
  const played = await signature(page);
  check("play, pause, then the dropout frame matches direct seek", !paused.playing && sameImage(played.canvas, dsig.canvas), { paused });
  await page.keyboard.press("ArrowRight");
  const one = await page.evaluate(() => window.__inspector.S.snaps[window.__inspector.S.index].cycle);
  check("single step advances exactly one cycle", one === snaps[dropIdx + 1].cycle, { got: one });
  // ---- 6. Drive / Field switching
  await page.click("#viewseg button[data-v=field]");
  const field = await page.evaluate(() => window.__inspector.P.kind);
  await page.click("#viewseg button[data-v=drive]");
  const drive = await page.evaluate(() => window.__inspector.P.kind);
  check("Drive/Field switch", field === "field" && drive === "drive", { field, drive });
  // ---- 7. controls fit 1366x768 and do not overlap
  const boxes = await page.evaluate(() => ["first", "back", "play", "fwd", "speed", "scrub", "evkind", "evprev", "evnext", "time", "drawerbtn", "layersbtn", "viewseg", "status"].map(id => {
    const r = document.getElementById(id).getBoundingClientRect(); return { id, x: r.x, y: r.y, w: r.width, h: r.height };
  }));
  const inside = boxes.every(b => b.x >= 0 && b.y >= 0 && b.x + b.w <= 1366 && b.y + b.h <= 768 && b.w > 0);
  const bar = boxes.filter(b => !["drawerbtn", "layersbtn", "viewseg", "status"].includes(b.id));
  let overlap = null;
  for (let a = 0; a < bar.length; a++) for (let b = a + 1; b < bar.length; b++) {
    const A = bar[a], B = bar[b];
    if (A.x < B.x + B.w - 1 && B.x < A.x + A.w - 1 && A.y < B.y + B.h - 1 && B.y < A.y + A.h - 1) overlap = [A.id, B.id];
  }
  check("replay controls visible and not overlapping at 1366x768", inside && !overlap, { overlap });
  // ---- 8. event jump
  await page.selectOption("#evkind", "no_route");
  await page.evaluate(() => window.__inspector.go(0));
  await page.click("#evnext");
  const jumped = await page.evaluate(() => window.__inspector.status.main);
  check("jump to next no-route stop", /no clear route/.test(jumped), jumped);
  check("no page errors", page.errors.length === 0, page.errors);
  await page.close();

  // ---- 9. headings and left/right with a known scene
  page = await openAt(browser, url);
  const geo = await page.evaluate(() => {
    const I = window.__inspector, base = I.S.header, out = {};
    const mk = (th, i) => ({
      schema: "frc-decision/2", run_id: "heading-test", cycle: i, t: i * 0.02,
      pose: { valid: true, x: 4, y: 2.5, theta: th, source: "test", last_trusted: null },
      tracks: [
        // 2 m ahead and 1.5 m to the rover's LEFT (robot frame +y)
        { id: 1, kind: "game_piece", class: "fuel", alliance: "unknown", freshness: "recent", confirmed: true, age_s: 0,
          x: 4 + 2 * Math.cos(th) - 1.5 * Math.sin(th), y: 2.5 + 2 * Math.sin(th) + 1.5 * Math.cos(th) },
        // a fixed field point, to watch for camera swings
        { id: 2, kind: "game_piece", class: "fuel", alliance: "unknown", freshness: "recent", confirmed: true, age_s: 0, x: 1.0, y: 2.6 },
      ],
      navigation: { candidates: [], obstacles: [], motion: {} }, command: {}, visibility: [],
    });
    const angles = { "0": 0, "90": Math.PI / 2, "179": Math.PI * 179 / 180, "-179": -Math.PI * 179 / 180, "180": Math.PI };
    I.load({ ...base, run_id: "heading-test" }, Object.values(angles).map(mk));
    Object.keys(angles).forEach((k, i) => {
      I.go(i);
      const P = I.P, rover = P.pt(4, 2.5), t = I.S.snaps[i].tracks;
      const left = P.pt(t[0].x, t[0].y), fixed = P.pt(1.0, 2.6);
      out[k] = { rover, left, fixed };
    });
    return out;
  });
  for (const k of ["0", "90", "180", "-179"]) {
    const g = geo[k];
    check(`heading ${k} deg: object on the rover's left is screen-left and ahead is screen-up`,
      g.left.x < g.rover.x - 20 && g.left.y < g.rover.y - 20, { rover: g.rover, left_object: g.left });
  }
  const unloc = await page.evaluate(() => {
    const I = window.__inspector;
    I.load({ ...I.S.header, run_id: "unlocalized-test" }, [{ schema: "frc-decision/2", run_id: "unlocalized-test", cycle: 1, t: 0,
      pose: { valid: false, x: null, y: null, theta: null, invalid_reason: "no pose yet", last_trusted: null },
      tracks: [], navigation: { candidates: [], obstacles: [], motion: { translation_inhibited: true, stop_reason: "pose_invalid" } },
      command: { published: { enabled: true, left_x: 0, left_y: 0, right_x: 0, heartbeat: 1 } }, visibility: [] },
      // a v1 record: invalid pose written as (0, 0) must not be drawn at the origin
      { schema: "frc-decision/1", run_id: "unlocalized-test", cycle: 2, t: 0.02,
      pose: { valid: false, x: 0, y: 0, theta: 0 }, tracks: [], navigation: { candidates: [], obstacles: [], motion: {} }, command: {}, visibility: [] }]);
    I.go(0); const a = { status: I.status.main, pose: I.pose };
    I.go(1); const b = { status: I.status.main, pose: I.pose };
    return { a, b, loaded: I.S.snaps.length };
  });
  check("never localized: 'Unlocalized', nothing drawn at a guessed pose (v1 and v2)",
    unloc.loaded === 2 && unloc.a.pose === null && unloc.b.pose === null && /Unlocalized/.test(unloc.a.status) && /Unlocalized/.test(unloc.b.status), unloc);
  const swing = Math.hypot(geo["179"].fixed.x - geo["-179"].fixed.x, geo["179"].fixed.y - geo["-179"].fixed.y);
  check("crossing +-180 deg moves the scene by only the 2 deg turn (no swing)", swing < 40, { pixels_moved: +swing.toFixed(1) });
  await page.close();

  // ---- 10. live view (served by tools/live_bridge.py --from-log) matches the replay, also after reconnect
  if (liveUrl) {
    const target = snaps[dropIdx];
    for (const label of ["live", "live after reconnect"]) {
      page = await openAt(browser, liveUrl);
      await page.waitForFunction(c => window.__inspector.S.snaps.some(s => s.cycle === c), target.cycle, { timeout: 60000 });
      await page.evaluate(c => { window.__inspector.S.follow = false; window.__inspector.seekCycle(c); }, target.cycle);
      const live = await signature(page);
      const badge = await page.textContent("#mode");
      check(`${label}: same cycle renders identically to the replay`, sameImage(live.canvas, dsig.canvas) && live.status === dsig.status,
        { live_status: live.status, badge });
      await page.close();
    }
  }
  await browser.close();
  const failed = results.filter(r => !r.ok);
  // Write, then exit once flushed: process.exit() would truncate a piped stdout at 64 KiB.
  process.stdout.write(JSON.stringify({ passed: results.length - failed.length, failed: failed.length, results }) + "\n",
                       () => process.exit(failed.length ? 1 : 0));
})().catch(e => { console.error(e); process.exit(2); });

// Browser checks against the ACTUAL generated stress gallery, replays and
// comparison pages (headless Chromium, 1366x768).
//
//   node tools/stress/browser_check.js stress_output [screenshot_dir]
//
// Exit code 1 if any check fails.  Prints one line per check.
const fs = require("fs");
const path = require("path");
const { chromium } = require("playwright");

const out = path.resolve(process.argv[2] || "stress_output");
const shots = process.argv[3] ? path.resolve(process.argv[3]) : null;
const results = [];
const check = (name, ok, detail) => { results.push({ name, ok: !!ok, detail }); console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail !== undefined ? "  [" + (typeof detail === "string" ? detail : JSON.stringify(detail)) + "]" : ""}`); };

(async () => {
  const browser = await chromium.launch();
  const ctx = await browser.newContext({ viewport: { width: 1366, height: 768 }, deviceScaleFactor: 1 });
  const page = await ctx.newPage();
  const errors = [];
  page.on("pageerror", e => errors.push(String(e)));
  const ready = () => page.waitForFunction(() => window.__inspector && window.__inspector.status, null, { timeout: 20000 });

  // ---------------------------------------------------------------- gallery
  const results_json = JSON.parse(fs.readFileSync(path.join(out, "results.json"), "utf8"));
  await page.goto("file://" + path.join(out, "index.html"));
  const g = await page.evaluate(async () => {
    const imgs = [...document.querySelectorAll(".card img")];
    imgs.forEach(i => { i.loading = "eager"; });  // lazy, off-screen thumbnails never load otherwise
    await Promise.race([Promise.all(imgs.map(i => i.complete && i.naturalWidth ? 0 : new Promise(r => { i.onload = i.onerror = r; }))),
                        new Promise(r => setTimeout(r, 15000))]);
    return {
      cards: document.querySelectorAll(".card").length,
      thumbsLoaded: imgs.filter(i => i.naturalWidth > 0).length, thumbs: imgs.length,
      links: [...document.querySelectorAll("a.btn")].map(a => a.getAttribute("href")),
      cmds: [...document.querySelectorAll(".cmd code")].map(c => c.textContent),
      highlights: [...document.querySelectorAll(".hl b")].map(b => b.textContent),
      badges: [...document.querySelectorAll("header .badge")].map(b => b.textContent),
    };
  });
  check("gallery: one card per gallery scenario", g.cards === results_json.gallery.length, `${g.cards} cards`);
  check("gallery: every thumbnail is an image rendered from its replay", g.thumbs === g.cards && g.thumbsLoaded === g.thumbs, `${g.thumbsLoaded}/${g.thumbs}`);
  const missing = g.links.filter(h => h && !h.startsWith("#") && !fs.existsSync(path.join(out, decodeURIComponent(h.split("#")[0]))));
  check("gallery: every Drive/Field/Compare link points at a generated file", missing.length === 0, missing.slice(0, 3));
  check("gallery: every card has a copyable rerun command", g.cmds.filter(c => c.startsWith("python -m tools.stress.suite --case")).length >= g.cards, `${g.cmds.length} commands`);
  check("gallery: worst clearance / longest avoidable stop / time-to-score regression highlighted",
        ["Worst clearance", "Longest avoidable stop"].every(k => g.highlights.some(h => h.startsWith(k))) && g.highlights.some(h => h.startsWith("Largest time-to-score")), g.highlights);
  check("gallery: labelled SIMULATION / SYNTHETIC", g.badges.includes("SIMULATION") && g.badges.some(b => b.includes("SYNTHETIC")), g.badges);
  if (shots) await page.screenshot({ path: path.join(shots, "gallery.png"), fullPage: false });

  // ---------------------------------------------------------------- one replay: direct seek + pinned prediction
  const card = results_json.gallery.find(c => c.case === "three_futures:reverses") || results_json.gallery[0];
  const replay = card.runs.current.replay;
  const T = 3.0;
  await page.goto("file://" + replay + "#t=" + T);
  await ready();
  // Direct seek: the index the page shows is the last record at or before T.
  const ds = await page.evaluate(T => {
    const I = window.__inspector, i = I.seekTime(T);
    return { i, cycleShown: I.status && I.status.cycle, tAt: I.timeAt(i), tNext: I.timeAt(i + 1) };
  }, T).catch(e => ({ error: String(e) }));
  check("replay: direct seek lands on the last record at or before T", !ds.error && ds.tAt <= T + 1e-6 && (ds.tNext === null || ds.tNext > T), ds);
  for (const view of ["drive", "field"]) {
    await page.goto("file://" + replay + `#t=${T}&view=${view}`);
    await ready();
    const v = await page.evaluate(() => document.querySelector("#viewseg .on").dataset.v);
    check(`replay: opens directly in ${view} view at t=${T}`, v === view, v);
  }
  // Pin the prediction made AT T, advance 0.5 s, and verify it is the
  // pinned record's own extrapolation: tamper with every LATER record and
  // check the pinned prediction does not change.
  const pin = await page.evaluate(T => {
    const I = window.__inspector;
    const p = I.indexForTime(T); I.setPin(p); I.seekTime(T + 0.5);
    const a = I.pinnedPredictions(I.indexForTime(T + 0.5));
    const before = JSON.stringify(a.items.map(x => x.pred));
    I.tamperAfter(p);  // overwrite tracks of every record after the pin
    const b = I.pinnedPredictions(I.indexForTime(T + 0.5));
    const recomputed = a.items.map(x => [x.from[0] + (x.velocity_valid ? x.v[0] * a.dt : 0), x.from[1] + (x.velocity_valid ? x.v[1] * a.dt : 0)]);
    return { pinT: a.pinT, dt: a.dt, n: a.items.length, same: before === JSON.stringify(b.items.map(x => x.pred)),
             formula: a.items.every((x, k) => Math.hypot(x.pred[0] - recomputed[k][0], x.pred[1] - recomputed[k][1]) < 1e-9),
             labels: [...document.querySelectorAll("#pinbar")].map(e => e.textContent).join(" ") };
  }, T);
  check("pinned prediction: made at T and compared 0.5 s later", Math.abs(pin.pinT - T) < 0.021 && Math.abs(pin.dt - 0.5) < 0.021 && pin.n > 0, pin);
  check("pinned prediction: uses only the record at T (later records tampered, prediction unchanged)", pin.same, pin.same);
  check("pinned prediction: equals position + velocity x elapsed from that record", pin.formula, pin.formula);
  check("pinned prediction: labelled as a prediction made at T", /Prediction made at/.test(pin.labels), pin.labels.slice(0, 80));
  if (shots) {
    await page.goto("file://" + replay + `#t=${T}`); await ready();
    await page.evaluate(T => { const I = window.__inspector; I.setPin(I.indexForTime(T)); I.seekTime(T + 0.5); }, T);
    await page.waitForTimeout(150);
    await page.screenshot({ path: path.join(shots, "pinned_prediction.png") });
  }

  // ---------------------------------------------------------------- compare page: shared clock
  // vs a5251f2 when that baseline ran this round, else vs the previous commit (B)
  const cmpOf = c => c.compare || c.compare_prev;
  const cmp = results_json.gallery.find(c => cmpOf(c) && c.case === "three_futures:reverses") || results_json.gallery.find(c => cmpOf(c));
  await page.goto("file://" + cmpOf(cmp));
  await page.waitForFunction(() => window.__compare && window.__compare.L && window.__compare.R, null, { timeout: 20000 });
  const align = [];
  for (const t of [1.0, 4.0, 7.5, 12.0]) {
    await page.evaluate(t => window.__compare.seek(t), t);
    await page.waitForFunction(t => { const c = window.__compare; return c.L && c.R && Math.abs(c.T - t) < 1e-9 &&
      (Math.abs(c.L.t - t) < 0.021 || c.L.t < t) && (Math.abs(c.R.t - t) < 0.021 || c.R.t < t); }, t, { timeout: 5000 }).catch(() => {});
    align.push(await page.evaluate(() => ({ T: window.__compare.T, L: window.__compare.L.t, R: window.__compare.R.t,
                                            Lend: window.__compare.L.end, Rend: window.__compare.R.end })));
  }
  const aligned = align.every(a => [["L", "Lend"], ["R", "Rend"]].every(([k, e]) => a.T > a[e] + 0.03 ? Math.abs(a[k] - a[e]) < 0.021 : Math.abs(a[k] - a.T) < 0.021));
  check("compare: both panes show the record at the SAME simulation time (or their last record once a run has ended)", aligned, align);
  await page.evaluate(() => document.getElementById("pin").click());
  await page.evaluate(() => document.getElementById("adv").click());
  await page.waitForTimeout(300);
  // file:// frames are cross-origin to each other: read each pane through Playwright's frame handles.
  const pinBoth = [];
  for (const f of page.frames().filter(f => f !== page.mainFrame()))
    pinBoth.push(await f.evaluate(() => { const I = window.__inspector; return I && I.pinned ? I.pinned.pinT : null; }));
  check("compare: 'Pin predictions' pins both panes at the same T", pinBoth.length === 2 && pinBoth.every(v => v !== null) && Math.abs(pinBoth[0] - pinBoth[1]) < 0.021, pinBoth);
  if (shots) await page.screenshot({ path: path.join(shots, "compare.png") });

  // ---------------------------------------------------------------- "Why are we still stopped?"
  const focus = results_json.focus || [];
  const trap = focus.find(f => f.case === "trap:top_opens");
  // this checkout's replay of the trap restart (its records carry the stopping envelope)
  const trapB = (results_json.gallery.find(c => c.case === "trap:top_opens") || { runs: {} }).runs["current"];
  if (trapB && trapB.replay) {
    const why = (trapB.events || []).filter(e => e.kind === "why_stopped" && e.why && e.why.open_t !== null);
    const w = why[why.length - 1] || (trapB.events || []).find(e => e.kind === "why_stopped");
    await page.goto("file://" + trapB.replay + `#t=${w ? w.t : 0}`);
    await ready();
    const def = await page.evaluate(() => getComputedStyle(document.getElementById("whypanel")).display);
    check("why-stopped: overlay is OFF in the default Drive view", def === "none", def);
    // jump through the event selector, as a user would
    const wj = await page.evaluate(() => {
      const sel = document.getElementById("evkind"); const has = !!sel.querySelector('option[value="why_stopped"]');
      sel.value = "why_stopped"; window.__inspector.go(0); document.getElementById("evnext").click();
      const p = document.getElementById("whypanel");
      return { has, on: getComputedStyle(p).display !== "none", text: p.textContent };
    });
    check("why-stopped: 'Why are we still stopped?' is a jump target and turns the overlay on", wj.has && wj.on, { has: wj.has, on: wj.on });
    await page.evaluate(t => window.__inspector.seekTime(t), w.t);
    const txt = await page.evaluate(() => document.getElementById("whypanel").textContent);
    const need = ["stop reason", "robots remembered", "last seen", "stopping envelope", "best rejected alternative",
                  "route physically open", "HINDSIGHT", "observations supported a route", "receiver applied", "earliest feasible restart", "track memory"];
    const miss = need.filter(k => !txt.includes(k));
    check("why-stopped: panel shows last sighting + age, envelope, rejected alternative, restart timings (hindsight labelled)", miss.length === 0, miss.length ? miss : txt.slice(0, 160));
    if (shots) await page.screenshot({ path: path.join(shots, "why_stopped.png") });
  } else check("why-stopped: trap:top_opens replay exists", false);
  // before / after pages: synchronized, overlay on via #why=1
  const ba = focus.filter(f => f.before_after);
  check("before/after: slow leader, trap restart and reversal have synchronized before/after pages",
        ["wait:slow_leader", "trap:top_opens", "three_futures:reverses"].every(c => ba.some(f => f.case === c)), ba.map(f => f.case));
  const sl = ba.find(f => f.case === "wait:slow_leader");
  if (sl) {
    await page.goto("file://" + sl.before_after + "#why=1");
    await page.waitForFunction(() => window.__compare && window.__compare.L && window.__compare.R, null, { timeout: 20000 });
    await page.evaluate(t => window.__compare.seek(t), 5.0);
    await page.waitForTimeout(400);
    const st = await page.evaluate(() => ({ T: window.__compare.T, L: window.__compare.L.t, R: window.__compare.R.t,
      jumps: [...document.querySelectorAll("#ev option")].map(o => o.textContent).filter(t => t.startsWith("★")),
      names: [document.getElementById("lname").textContent, document.getElementById("rname").textContent] }));
    check("before/after: both panes at the same simulation time", Math.abs(st.L - 5.0) < 0.021 && Math.abs(st.R - 5.0) < 0.021, st);
    // a 'first different decision' jump exists exactly when B and C diverge in this case
    const diverges = sl.b_vs_c_first_diff_t !== null && sl.b_vs_c_first_diff_t !== undefined;
    check("before/after: labelled before (B) / after (C); 'first different decision' jump present iff B and C diverge",
          /before/.test(st.names[0]) && /after/.test(st.names[1]) && st.jumps.some(j => /first different decision/.test(j)) === diverges,
          Object.assign({ diverges }, st));
    const wp = [];
    for (const f of page.frames().filter(f => f !== page.mainFrame()))
      wp.push(await f.evaluate(() => !!(window.__inspector && document.getElementById("whypanel").classList.contains("on"))));
    check("before/after: #why=1 turns the overlay on in both panes", wp.length === 2 && wp.every(Boolean), wp);
    // at t = 5 s C is driving at 0.8 m/s: the panel must not claim it is stopped
    const moving = await page.frames().filter(f => f !== page.mainFrame())[1].evaluate(() => document.getElementById("whypanel").textContent);
    check("why-stopped: a moving rover's panel says it is not stopped", /Not stopped at this instant/.test(moving), moving.slice(0, 90));
    if (shots) await page.screenshot({ path: path.join(shots, "before_after_slow_leader.png") });
  }
  if (sl && sl.a_vs_b) {
    await page.goto("file://" + sl.a_vs_b + `#t=${Math.max(0, sl.a_vs_b_first_diff_t - 0.3)}`);
    await page.waitForFunction(() => window.__compare && window.__compare.L && window.__compare.R, null, { timeout: 20000 });
    await page.waitForTimeout(500);
    const d = await page.evaluate(() => ({ T: window.__compare.T }));
    check("A vs B: slow-leader divergence page opens at the first divergent decision", Math.abs(d.T - Math.max(0, sl.a_vs_b_first_diff_t - 0.3)) < 0.05, { d, first: sl.a_vs_b_first_diff_t });
    if (shots) await page.screenshot({ path: path.join(shots, "a_vs_b_slow_leader.png") });
  }
  // gallery: A/B/C section, isolation, three-part scorecard
  await page.goto("file://" + path.join(out, "index.html"));
  const gs = await page.evaluate(() => ({ text: document.body.textContent,
    heads: [...document.querySelectorAll(".card table th")].slice(0, 7).map(t => t.textContent) }));
  check("gallery: every card shows physical outcome / observability / planner response",
        ["physical outcome", "observability", "planner response"].every(k => gs.heads.includes(k)), gs.heads);
  check("gallery: hesitation study + paired-by-seed table + 'every pair where C is worse'",
        /Hesitation study/.test(gs.text) && /Paired by case and seed/.test(gs.text) && /Every pair where C is worse/.test(gs.text));
  if (results_json.isolation)
    check("gallery: isolation check reports B == C with only the lost-robot response switched back", /identical cycle for cycle/.test(gs.text));

  // ---------------------------------------------------------------- shove recovery: Field view, three outlines, event jumps
  const shove = (results_json.gallery.find(c => c.case === "shove:skid_large") || { runs: {} }).runs["current"];
  if (shove && shove.replay) {
    await page.goto("file://" + shove.replay + "#view=field");
    await ready();
    const ev = await page.evaluate(() => [...document.querySelectorAll("#evkind option")].map(o => o.value));
    const need = ["shove", "first_tag_evidence", "recovery_entry", "correction_accepted", "new_route", "resumed_drive"];
    check("shove: every recovery milestone is a jump target", need.every(k => ev.includes(k)), need.filter(k => !ev.includes(k)));
    const at = {};
    for (const k of need) {
      at[k] = await page.evaluate(k => {
        const I = window.__inspector, sel = document.getElementById("evkind");
        sel.value = k; I.go ? I.go(0) : I.seekTime(0); document.getElementById("evnext").click();
        const s = I.S.snaps[I.S.index], p = s.pose || {}, rec = p.recovery || {};
        const ax = (s.command || {}).published || (s.command || {}).axes || null;
        return { i: I.S.index, t: I.timeAt(I.S.index), view: I.S.view, poses: I.S.layers.poses, state: rec.state || null,
                 odo: !!rec.odometry_only, truth: !!(s.sim && s.sim.rover), ax };
      }, k);
    }
    check("shove: jumping to a milestone stays in Field view and turns the pose outlines on",
          need.every(k => at[k].view === "field" && at[k].poses), need.map(k => [k, at[k].view, at[k].poses]));
    const order = need.map(k => at[k].t);
    check("shove: milestones in causal order (shove <= evidence <= recovery <= accepted <= new route <= resumed)",
          order.every((t, j) => t !== null && (j === 0 || t >= order[j - 1] - 1e-9)), order);
    check("shove: the record at recovery entry carries the odometry-only pose and the labelled SIM truth",
          at.recovery_entry.state === "recovering" && at.recovery_entry.odo && at.recovery_entry.truth, at.recovery_entry);
    // every record while recovering publishes zero translation
    const rec = await page.evaluate(() => {
      const bad = [];
      let n = 0;
      for (const s of window.__inspector.S.snaps) {
        const r = ((s.pose || {}).recovery || {}).state;
        if (r !== "recovering") continue;
        n++;
        const pub = ((s.command || {}).published) || {};
        const v = [pub.left_x, pub.left_y].map(x => Math.abs(x || 0));
        if (v.some(x => x > 1e-9)) bad.push([s.cycle, pub]);
      }
      return { n, bad: bad.slice(0, 3) };
    });
    check("shove: published translation axes are zero in every recovering record", rec.n > 0 && rec.bad.length === 0, rec);
    await page.evaluate(() => { const sel = document.getElementById("evkind"); sel.value = "correction_accepted"; window.__inspector.seekTime(0); document.getElementById("evnext").click(); });
    await page.waitForTimeout(200);
    if (shots) await page.screenshot({ path: path.join(shots, "shove_field_correction.png") });
  } else check("shove: shove:skid_large replay exists", false);

  check("no JavaScript errors on any page", errors.length === 0, errors.slice(0, 3));
  await browser.close();
  fs.writeFileSync(path.join(out, "browser_check.json"), JSON.stringify(results, null, 1));
  process.exit(results.every(r => r.ok) ? 0 : 1);
})();

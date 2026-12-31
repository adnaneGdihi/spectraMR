/* Hub views: one render function per section, re-run on every state change. */
(function () {
  "use strict";
  var X = window.X, IX = window.XINDEX, V = {};
  var ui = { cols: (IX.headline || []).slice(), band: "corrected_mse", sx: "bias_squared", sy: "rep_variance",
    trainM: "loss", valM: null, logy: false, smooth: 0.6, slA: null, slB: "", slM: null, rnQ: "", rnS: "" };
  var LB_TOP = 25;
  var metrics = Object.keys(IX.directions).filter(function (m) { return IX.directions[m]; }).sort();
  var ctl = function (id, html, bind) { var n = document.getElementById(id); n.innerHTML = html; bind(n); };
  var gpuShort = function (g) { return (g || "").replace(/^(Tesla|NVIDIA)\s+/, "").replace(/-PCIE.*|-SXM.*/, ""); };

  /* ---------- overview ---------- */
  V.overview = function () {
    var runs = X.runsShown(), tests = X.testsShown();
    var ok = runs.filter(function (r) { return r.status === "success"; }).length;
    var bad = runs.filter(function (r) { return r.status === "failed"; }).length;
    var hrs = runs.reduce(function (s, r) { return s + (r.duration_h || 0); }, 0);
    var tested = new Set(tests.map(function (t) { return t.run; })).size;
    var other = runs.length - ok - bad, byGpu = {};
    runs.forEach(function (r) { var g = gpuShort(r.gpu) || "an unknown GPU"; byGpu[g] = (byGpu[g] || 0) + (r.duration_h || 0); });
    var topGpu = Object.keys(byGpu).sort(function (a, b) { return byGpu[b] - byGpu[a]; })[0];
    var missing = runs.filter(function (r) { return /^not on disk/.test(r.status); }).length;
    X.tiles("x-tiles", [["Runs", runs.length, X.page.campaign ? "" : new Set(runs.map(function (r) { return r.campaign; })).size + " campaigns"],
      ["Finished", ok, missing ? missing + " never written" : other ? other + " without a summary" : ""],
      ["Crashed", bad, "", bad ? "bad" : ""],
      ["Tested", tested + " of " + runs.length, "in " + ({ all: "any folder", newest: "their newest folder" }[X.state.variant] || X.state.variant)],
      ["GPU hours", hrs.toFixed(0), topGpu && hrs ? Math.round(100 * byGpu[topGpu] / hrs) + "% on " + topGpu : ""]]);
    if (!document.getElementById("x-status") || !X.absent("compute", hrs ? null : "No run recorded its duration.")) return;
    var camps = Array.from(new Set(runs.map(function (r) { return r.campaign; }))).sort();
    var gpus = Array.from(new Set(runs.map(function (r) { return gpuShort(r.gpu) || "unknown"; })));
    var gt = gpus.map(function (g, i) {
      return { type: "bar", orientation: "h", name: g, y: camps, marker: { color: g === "unknown" ? IX.palette.overflow : X.colour(i) },
        x: camps.map(function (c) { return runs.filter(function (r) { return r.campaign === c && (gpuShort(r.gpu) || "unknown") === g; })
          .reduce(function (s, r) { return s + (r.duration_h || 0); }, 0); }),
        hovertemplate: "%{y}<br>" + g + ": %{x:.0f} GPU hours<extra></extra>" };
    });
    X.plot("x-status", gt, { barmode: "stack", height: 110 + 24 * camps.length, margin: { l: 10, r: 20, t: 40, b: 40 },
      yaxis: { automargin: true, autorange: "reversed" }, xaxis: { title: { text: "GPU hours" } },
      legend: { orientation: "h", x: 0, y: 1.0, yanchor: "bottom" } });
  };

  /* ---------- leaderboard ---------- */
  function testRows() {
    var tests = X.testsShown(), man = {};
    tests.forEach(function (t) { man[t.manifest] = (man[t.manifest] || 0) + 1; });
    var modal = Object.keys(man).sort(function (a, b) { return man[b] - man[a]; })[0];
    return tests.map(function (t) {
      var r = X.runs[t.run], row = Object.assign({ _t: t, name: X.testLabel(t), campaign: r.campaign, R: r.R, pattern: r.pattern,
        gpu: gpuShort(r.gpu), ckpt: X.ckpt(t), n: t.n_cases }, t.metrics);
      row._flag = t.manifest !== modal;
      return row;
    });
  }
  V.leaderboard = function () {
    var m = X.state.metric, dir = X.better(m);
    if (!X.absent("leaderboard", m && X.testsShown().length ? null : "No run here has a test score in this inference folder. Run the test pass (campaign infer) and rebuild the hub.")) return;
    ctl("x-lb-ctl", "<label>Metric " + X.select(X.metricOpts(metrics), m, "id='x-lb-m'") + "</label>" +
      "<details><summary>Table columns</summary><div class='x-grid'>" + metrics.map(function (k) {
        return "<label><input type='checkbox' data-col='" + k + "'" + (ui.cols.indexOf(k) >= 0 ? " checked" : "") + "> " + X.esc(X.name(k)) + "</label>"; }).join("") +
      "</div></details><span class='meta' id='x-lb-note'></span>", function (n) {
      n.querySelector("#x-lb-m").onchange = function (e) { X.state.metric = e.target.value; X.emit("metric"); };
      n.querySelectorAll("[data-col]").forEach(function (cb) { cb.onchange = function () {
        ui.cols = Array.from(n.querySelectorAll("[data-col]:checked")).map(function (x) { return x.dataset.col; }); V.leaderboard(); }; });
    });
    var all = testRows().filter(function (r) { return r[m] != null; }), kinds = {};
    all.sort(function (a, b) { return dir === "lower" ? a[m] - b[m] : b[m] - a[m]; });
    var rows = ui.lbAll ? all : all.slice(0, LB_TOP);
    all.forEach(function (r) { var k = r._t.weights || "?"; kinds[k] = (kinds[k] || 0) + 1; });
    var mixed = Object.keys(kinds).length > 1 ? "Mixed checkpoints: " + Object.keys(kinds).map(function (k) { return kinds[k] + "× " + k; }).join(", ") + ". " : "";
    document.getElementById("x-lb-note").textContent = mixed + (all.some(function (r) { return r._flag; }) ? "Highlighted rows were tested on a different manifest." : "");
    var more = document.getElementById("x-lb-more");
    more.hidden = all.length <= LB_TOP;
    more.textContent = ui.lbAll ? "Show the top " + LB_TOP + " only" : "Show all " + all.length + " rows";
    more.onclick = function () { ui.lbAll = !ui.lbAll; V.leaderboard(); };
    all.forEach(function (r) { r.zf = X.zf(r, m); r.d_zf = r.zf != null ? r[m] - r.zf : null; });
    var hasZf = all.some(function (r) { return r.zf != null; });
    var keys = rows.map(function (r) { return r._t.key; }), ticks = X.cats(rows);
    var colours = rows.map(function (r) { return /supervised_bound/.test(r.name) ? X.tok("baseline") : X.campaignColour[r.campaign]; });
    var traces = [];
    if (hasZf) {
      traces.push({ type: "scatter", mode: "lines", hoverinfo: "skip", showlegend: false, line: { color: X.tok("rule-strong"), width: 2 },
        x: rows.flatMap(function (r) { return r.zf == null ? [null, null, null] : [r.zf, r[m], null]; }), y: rows.flatMap(function (r) { return [r._t.key, r._t.key, null]; }) });
      traces.push({ type: "scatter", mode: "markers", name: "zero-filled input", y: keys, x: rows.map(function (r) { return r.zf; }),
        marker: { symbol: "line-ns-open", size: 12, color: X.tok("muted"), line: { width: 2 } }, hovertemplate: "zero-filled %{x:.5g}<extra></extra>" });
    }
    traces.push({ type: "scatter", mode: "markers", name: "reconstruction", y: keys, x: rows.map(function (r) { return r[m]; }),
      marker: { size: 10, color: colours, line: { width: 1, color: X.tok("surface") } },
      customdata: rows.map(function (r) { return [r.name, r.campaign, r.gpu, r.ckpt, r.d_zf == null ? "" : X.signed(r.d_zf) + " over zero-filled"]; }),
      hovertemplate: "%{customdata[0]}<br>" + X.name(m) + " %{x:.5g}<br>%{customdata[4]}<br>%{customdata[1]}<br>%{customdata[2]} · %{customdata[3]}<extra></extra>" });
    X.plot("x-lb-chart", traces, { height: 90 + 20 * rows.length, margin: { l: 10, t: 30 }, legend: { orientation: "h", x: 0, y: 1, yanchor: "bottom" },
      yaxis: { autorange: "reversed", automargin: true, tickfont: { size: 11 }, type: "category", tickmode: "array", tickvals: keys, ticktext: ticks },
      xaxis: { title: { text: X.label(m) } } });
    var fixed = X.lift((X.page.campaign ? [] : [{ key: "campaign", label: "Campaign" }]).concat([{ key: "R", label: "R", num: true }, { key: "pattern", label: "Pattern" }, { key: "gpu", label: "GPU" },
      { key: "ckpt", label: "Checkpoint" }, { key: "n", label: "Cases", num: true }]), all);
    var cols = [{ key: "name", label: "Run", fmt: function (r) { return "<span title='" + X.esc(X.runs[r._t.run].name) + "'>" + X.runLink(X.runs[r._t.run], r.name) + "</span>"; } }]
      .concat([m].concat(hasZf ? ["d_zf"] : [], X.distinct([m].concat(ui.cols), all, function (r, k) { return r[k]; }).filter(function (c) { return c !== m && all.some(function (r) { return r[c] != null; }); })).map(function (k) {
        return { key: k, label: k === "d_zf" ? "Over zero-filled" : X.label(k), title: k === "d_zf" ? "Score minus its zero-filled input" : k, num: true, dir: X.better(k === "d_zf" ? m : k) }; }))
      .concat(fixed.cols);
    document.getElementById("x-lb-note").textContent += fixed.note ? " Every row: " + fixed.note + "." : "";
    X.table("x-lb-table", cols, all, { sortKey: m, asc: dir === "lower", max: ui.lbAll ? 1000 : LB_TOP, pick: function (r) { return r._t.run; } });
  };

  /* ---------- bands ---------- */
  V.bands = function () {
    var rows = testRows(), of = function (q, b) { return "band_" + q + "_" + b; };
    var fams = Array.from(new Set(metrics.filter(function (k) { return /^band_.*_low$/.test(k) && rows.some(function (r) { return r[k] != null; }); })
      .map(function (k) { return k.replace(/^band_|_low$/g, ""); }))).sort();
    if (!X.absent("bands", fams.length ? null : "No run shown scored the band metrics. They are chosen in <code>validation.scoring.compute</code>.")) return;
    if (fams.indexOf(ui.band) < 0) ui.band = fams[0];
    var title = function (q) { return X.label(of(q, "low")).replace(", low band", ""); };
    ctl("x-band-ctl", "<label>Quantity " + X.select(fams.map(function (q) { return [q, title(q)]; }), ui.band, "id='x-band-f'") + "</label>", function (n) {
      n.querySelector("#x-band-f").onchange = function (e) { ui.band = e.target.value; V.bands(); }; });
    rows = rows.filter(function (r) { return r[of(ui.band, "low")] != null; });
    var lab = rows.map(function (r) { return r._t.key; }), ticks = X.cats(rows), steps = (IX.bands || {})[X.dark() ? "dark" : "light"] || [];
    var span = { type: "scatter", mode: "lines", hoverinfo: "skip", showlegend: false, line: { color: X.tok("rule-strong"), width: 2 },
      x: rows.flatMap(function (r) { var v = ["low", "mid", "high"].map(function (b) { return r[of(ui.band, b)]; }); return [Math.min.apply(null, v), Math.max.apply(null, v), null]; }),
      y: lab.flatMap(function (k) { return [k, k, null]; }) };
    X.plot("x-band-chart", [span].concat(["low", "mid", "high"].map(function (b, i) {
      return { type: "scatter", mode: "markers", name: b + " band", y: lab, x: rows.map(function (r) { return r[of(ui.band, b)]; }), text: ticks,
        marker: { color: steps[i], size: 11, symbol: ["circle", "diamond", "square"][i], line: { width: 1, color: X.tok("page") } }, hovertemplate: "%{text}<br>" + b + " band %{x:.4g}<extra></extra>" };
    })), { height: 130 + 22 * rows.length, margin: { l: 10, r: 20, t: 40, b: 50 }, legend: { orientation: "h", x: 0, y: 1, yanchor: "bottom" },
      yaxis: { type: "category", autorange: "reversed", automargin: true, tickmode: "array", tickvals: lab, ticktext: ticks }, xaxis: { rangemode: "tozero", title: { text: title(ui.band) } } });
  };

  /* ---------- sweep ---------- */
  V.sweep = function () {
    var m = X.state.metric, groups = {};
    ctl("x-sw-ctl", "<span class='meta'>Metric follows the leaderboard: " + X.esc(X.label(m)) + "</span>", function () {});
    testRows().forEach(function (r) {
      if (r.R == null || r[m] == null) return;
      var base = r._t.run && X.runs[r._t.run].name.replace(/_m4raw/, "").replace(/_(cart|poisson|radial)(?=_|$)/, "").replace(/_r\d+(?=_|$)/, "");
      var k = base + " · " + (r.pattern || "?") + (X.state.variant === "all" ? " · " + r._t.variant : "");
      (groups[k] = groups[k] || []).push(r);
    });
    var keys = Object.keys(groups).filter(function (k) { return new Set(groups[k].map(function (r) { return r.R; })).size > 1; }).sort();
    if (!X.absent("sweep", keys.length ? null : "No method shown was tested at more than one acceleration.")) return;
    X.plot("x-sw-chart", keys.map(function (k, i) {
      var g = groups[k].sort(function (a, b) { return a.R - b.R; });
      return { type: "scatter", mode: "lines+markers", name: k, x: g.map(function (r) { return r.R; }), y: g.map(function (r) { return r[m]; }),
        line: { color: X.colour(i), dash: /supervised_bound/.test(k) ? "dash" : "solid" }, text: g.map(function (r) { return r.name; }),
        hovertemplate: "%{text}<br>R %{x}<br>" + X.name(m) + " %{y:.5g}<extra></extra>" };
    }), { height: 460, xaxis: { type: "log", dtick: Math.log10(2), title: { text: "Acceleration R" } }, yaxis: { title: { text: X.label(m) } },
      legend: { orientation: "v", x: 1.02, y: 1 } });
  };

  /* ---------- scatter ---------- */
  // The rows no other row beats on both metrics; empty when either metric has no better side.
  function front(rows) {
    var sx = { higher: 1, lower: -1 }[X.better(ui.sx)], sy = { higher: 1, lower: -1 }[X.better(ui.sy)];
    if (!sx || !sy || ui.sx === ui.sy) return [];
    return rows.filter(function (a) { return !rows.some(function (b) {
      var dx = sx * (b[ui.sx] - a[ui.sx]), dy = sy * (b[ui.sy] - a[ui.sy]); return dx >= 0 && dy >= 0 && dx + dy > 0; }); })
      .sort(function (a, b) { return a[ui.sx] - b[ui.sx]; });
  }
  V.scatter = function () {
    var all = testRows(), have = metrics.filter(function (m) { return all.some(function (r) { return r[m] != null; }); });
    if (!X.absent("scatter", have.length > 1 && all.length > 1 ? null : "Fewer than two runs shown have two test metrics to compare.")) return;
    if (have.indexOf(ui.sx) < 0) ui.sx = have[0];
    if (have.indexOf(ui.sy) < 0) ui.sy = have[1];
    ctl("x-sc-ctl", "<label>x " + X.select(X.metricOpts(have), ui.sx, "id='x-sc-x'") + "</label><label>y " + X.select(X.metricOpts(have), ui.sy, "id='x-sc-y'") + "</label>", function (n) {
      n.querySelector("#x-sc-x").onchange = function (e) { ui.sx = e.target.value; V.scatter(); };
      n.querySelector("#x-sc-y").onchange = function (e) { ui.sy = e.target.value; V.scatter(); }; });
    var rows = all.filter(function (r) { return r[ui.sx] != null && r[ui.sy] != null; }), byC = {}, best = front(rows);
    rows.forEach(function (r) { (byC[r.campaign] = byC[r.campaign] || []).push(r); });
    var line = best.length > 1 ? [{ type: "scatter", mode: "lines", showlegend: false, hoverinfo: "skip", x: best.map(function (r) { return r[ui.sx]; }), y: best.map(function (r) { return r[ui.sy]; }),
      line: { color: X.tok("rule-strong"), width: 2, dash: "dot" } }] : [];
    X.plot("x-sc-chart", line.concat(Object.keys(byC).sort().map(function (c) {
      return { type: "scatter", mode: "markers+text", name: c, x: byC[c].map(function (r) { return r[ui.sx]; }), y: byC[c].map(function (r) { return r[ui.sy]; }),
        text: byC[c].map(function (r) { return best.length <= 8 && best.indexOf(r) >= 0 ? r.name : ""; }), textposition: "top right", cliponaxis: false, textfont: { size: 11, color: X.tok("ink-2") },
        customdata: byC[c].map(function (r) { return r.name; }), marker: { size: 10, color: X.campaignColour[c], line: { width: 1, color: X.tok("page") } },
        hovertemplate: "%{customdata}<br>" + X.name(ui.sx) + " %{x:.4g}<br>" + X.name(ui.sy) + " %{y:.4g}<extra></extra>" };
    })), { height: 480, margin: { r: 120 }, showlegend: Object.keys(byC).length > 1, xaxis: { title: { text: X.label(ui.sx) } }, yaxis: { title: { text: X.label(ui.sy) } } });
  };

  window.XV = V; window.XUI = ui; window.XMETRICS = metrics; window.XTESTROWS = testRows; window.XGPU = gpuShort;
})();

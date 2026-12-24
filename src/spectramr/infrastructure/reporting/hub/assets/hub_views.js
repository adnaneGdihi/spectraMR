/* Hub views: one render function per section, re-run on every state change. */
(function () {
  "use strict";
  var X = window.X, IX = window.XINDEX, V = {};
  var HEADLINE = ["sense_psnr", "sense_ssim", "psnr", "ssim", "reference_noise_corrected_mse", "bias_squared", "rep_variance", "hfen"];
  var ui = { cols: HEADLINE.filter(function (m) { return m in IX.directions; }), band: "corrected_mse", sx: "bias_squared", sy: "rep_variance",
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
    var nCamp = new Set(runs.map(function (r) { return r.campaign; })).size;
    document.getElementById("x-summary").textContent = runs.length + " runs in " + nCamp + " campaign" + (nCamp === 1 ? "" : "s") + ": " +
      ok + " finished, " + bad + " crashed" + (other ? ", " + other + " with another status" : "") + ". " +
      tested + " have a test score in the " + X.state.variant + " folder. They used " + hrs.toFixed(0) + " GPU hours" +
      (topGpu && hrs ? ", " + Math.round(100 * byGpu[topGpu] / hrs) + "% of them on " + topGpu : "") + ".";
    if (X.page.campaign) { document.getElementById("x-status").innerHTML = ""; return; }
    var camps = Array.from(new Set(runs.map(function (r) { return r.campaign; }))).sort();
    var gpus = Array.from(new Set(runs.map(function (r) { return gpuShort(r.gpu) || "unknown"; })));
    var gt = gpus.map(function (g, i) {
      return { type: "bar", orientation: "h", name: g, y: camps, marker: { color: g === "unknown" ? IX.palette.overflow : X.colour(i) },
        x: camps.map(function (c) { return runs.filter(function (r) { return r.campaign === c && (gpuShort(r.gpu) || "unknown") === g; })
          .reduce(function (s, r) { return s + (r.duration_h || 0); }, 0); }),
        hovertemplate: "%{y}<br>" + g + ": %{x:.0f} GPU hours<extra></extra>" };
    });
    X.plot("x-status", gt, { barmode: "stack", height: 110 + 24 * camps.length, margin: { l: 10, r: 20, t: 40, b: 40 },
      yaxis: { automargin: true, autorange: "reversed" }, xaxis: { title: { text: "GPU hours, by GPU family" } },
      legend: { orientation: "h", x: 0, y: 1.0, yanchor: "bottom" } });
  };

  /* ---------- leaderboard ---------- */
  function testRows() {
    var tests = X.testsShown(), man = {};
    tests.forEach(function (t) { man[t.manifest] = (man[t.manifest] || 0) + 1; });
    var modal = Object.keys(man).sort(function (a, b) { return man[b] - man[a]; })[0];
    return tests.map(function (t) {
      var r = X.runs[t.run], row = Object.assign({ _t: t, name: X.testLabel(t), campaign: r.campaign, R: r.R, pattern: r.pattern,
        gpu: gpuShort(r.gpu), ckpt: (t.weights || "?") + "@" + (t.weights_iteration || "?"), n: t.n_cases }, t.metrics);
      row._flag = t.manifest !== modal;
      return row;
    });
  }
  V.leaderboard = function () {
    var m = X.state.metric, dir = X.better(m);
    if (!m) {  // no run here has a test score yet
      document.getElementById("x-lb-ctl").innerHTML = "";
      document.getElementById("x-lb-more").hidden = true;
      document.getElementById("x-lb-chart").innerHTML = "<p class='empty'>No run here has a test score yet. Run the test pass (campaign infer) and rebuild the hub.</p>";
      document.getElementById("x-lb-table").innerHTML = "";
      return;
    }
    ctl("x-lb-ctl", "<label>Metric " + X.select(metrics.map(function (k) { return [k, X.label(k)]; }), m, "id='x-lb-m'") + "</label>" +
      "<details><summary>Table columns</summary><div class='x-grid'>" + metrics.map(function (k) {
        return "<label><input type='checkbox' data-col='" + k + "'" + (ui.cols.indexOf(k) >= 0 ? " checked" : "") + "> " + k + "</label>"; }).join("") +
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
    document.getElementById("x-lb-note").textContent = mixed + "Highlighted rows were tested on a different manifest.";
    var more = document.getElementById("x-lb-more");
    more.hidden = all.length <= LB_TOP;
    more.textContent = ui.lbAll ? "Show the top " + LB_TOP + " only" : "Show all " + all.length + " rows";
    more.onclick = function () { ui.lbAll = !ui.lbAll; V.leaderboard(); };
    var zfKey = "zf_" + m.replace(/^sense_/, ""), hasZf = zfKey !== m && all.some(function (r) { return r[zfKey] != null; });
    var keys = rows.map(function (r) { return r._t.key; }), ticks = X.cats(rows);
    all.forEach(function (r) { r.d_zf = hasZf && r[zfKey] != null ? r[m] - r[zfKey] : null; });
    var colours = rows.map(function (r) { return /supervised_bound/.test(r.name) ? X.tok("baseline") : X.campaignColour[r.campaign]; });
    var traces = [];
    if (hasZf) {
      traces.push({ type: "scatter", mode: "lines", hoverinfo: "skip", showlegend: false, line: { color: X.tok("rule-strong"), width: 2 },
        x: rows.flatMap(function (r) { return [r[zfKey], r[m], null]; }), y: rows.flatMap(function (r) { return [r._t.key, r._t.key, null]; }) });
      traces.push({ type: "scatter", mode: "markers", name: "zero-filled (" + zfKey + ")", y: keys, x: rows.map(function (r) { return r[zfKey]; }),
        marker: { symbol: "line-ns-open", size: 12, color: X.tok("muted"), line: { width: 2 } }, hovertemplate: "zero-filled %{x:.5g}<extra></extra>" });
    }
    traces.push({ type: "scatter", mode: "markers", name: "model", y: keys, x: rows.map(function (r) { return r[m]; }),
      marker: { size: 10, color: colours, line: { width: 1, color: X.tok("surface") } },
      customdata: rows.map(function (r) { return [r.name, r.campaign, r.gpu, r.ckpt, r.d_zf == null ? "" : "Δ vs ZF " + X.fmt(r.d_zf)]; }),
      hovertemplate: "%{customdata[0]}<br>" + m + " = %{x:.5g}<br>%{customdata[4]}<br>%{customdata[1]}<br>%{customdata[2]} · %{customdata[3]}<extra></extra>" });
    X.plot("x-lb-chart", traces, { height: 90 + 20 * rows.length, margin: { l: 10, t: 30 }, legend: { orientation: "h", x: 0, y: 1, yanchor: "bottom" },
      yaxis: { autorange: "reversed", automargin: true, tickfont: { size: 11 }, type: "category", tickmode: "array", tickvals: keys, ticktext: ticks },
      xaxis: { title: { text: X.label(m) } } });
    var cols = [{ key: "name", label: "Run", fmt: function (r) {
        return X.runLink(X.runs[r._t.run], r.name); } },
      { key: "campaign", label: "Campaign" }, { key: "R", label: "R", num: true }, { key: "pattern", label: "Pattern" }, { key: "gpu", label: "GPU" },
      { key: "ckpt", label: "Checkpoint" }, { key: "n", label: "Cases", num: true }]
      .concat(hasZf ? [{ key: "d_zf", label: "Δ vs ZF", num: true, dir: X.better(m) }] : [])
      .concat([m].concat(ui.cols.filter(function (c) { return c !== m; })).map(function (k) { return { key: k, label: X.label(k), num: true, dir: X.better(k) }; }));
    X.table("x-lb-table", cols, all, { sortKey: m, asc: dir === "lower", pick: function (r) { return r._t.run; } });
  };

  /* ---------- bands ---------- */
  V.bands = function () {
    var fams = Array.from(new Set(metrics.filter(function (k) { return /^band_.*_(low|mid|high)$/.test(k); })
      .map(function (k) { return k.replace(/^band_|_(low|mid|high)$/g, ""); }))).sort();
    if (fams.indexOf(ui.band) < 0) ui.band = fams[0];
    ctl("x-band-ctl", "<label>Band quantity " + X.select(fams, ui.band, "id='x-band-f'") + "</label>", function (n) {
      n.querySelector("#x-band-f").onchange = function (e) { ui.band = e.target.value; V.bands(); }; });
    var rows = testRows().filter(function (r) { return r["band_" + ui.band + "_low"] != null; });
    var lab = rows.map(function (r) { return r._t.key; }), ticks = X.cats(rows);
    X.plot("x-band-chart", ["low", "mid", "high"].map(function (b, i) {
      return { type: "bar", name: b, x: lab, y: rows.map(function (r) { return r["band_" + ui.band + "_" + b]; }), marker: { color: X.colour(i) } };
    }), { barmode: "group", height: 520, legend: { orientation: "h", x: 0, y: 1.02, yanchor: "bottom" }, xaxis: { tickangle: -40, tickfont: { size: 10 }, type: "category", tickmode: "array", tickvals: lab, ticktext: ticks }, yaxis: { title: { text: X.label("band_" + ui.band + "_low").replace("_low", "") } } });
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
    X.plot("x-sw-chart", keys.map(function (k, i) {
      var g = groups[k].sort(function (a, b) { return a.R - b.R; });
      return { type: "scatter", mode: "lines+markers", name: k, x: g.map(function (r) { return r.R; }), y: g.map(function (r) { return r[m]; }),
        line: { color: X.colour(i), dash: /supervised_bound/.test(k) ? "dash" : "solid" }, text: g.map(function (r) { return r.name; }),
        hovertemplate: "%{text}<br>R=%{x}<br>" + m + "=%{y:.5g}<extra></extra>" };
    }), { height: 460, xaxis: { type: "log", dtick: Math.log10(2), title: { text: "acceleration R" } }, yaxis: { title: { text: X.label(m) } },
      legend: { orientation: "v", x: 1.02, y: 1 } });
  };

  /* ---------- scatter ---------- */
  V.scatter = function () {
    ctl("x-sc-ctl", "<label>x " + X.select(metrics, ui.sx, "id='x-sc-x'") + "</label><label>y " + X.select(metrics, ui.sy, "id='x-sc-y'") + "</label>", function (n) {
      n.querySelector("#x-sc-x").onchange = function (e) { ui.sx = e.target.value; V.scatter(); };
      n.querySelector("#x-sc-y").onchange = function (e) { ui.sy = e.target.value; V.scatter(); }; });
    var rows = testRows().filter(function (r) { return r[ui.sx] != null && r[ui.sy] != null; }), byC = {};
    rows.forEach(function (r) { (byC[r.campaign] = byC[r.campaign] || []).push(r); });
    X.plot("x-sc-chart", Object.keys(byC).sort().map(function (c) {
      return { type: "scatter", mode: "markers", name: c, x: byC[c].map(function (r) { return r[ui.sx]; }), y: byC[c].map(function (r) { return r[ui.sy]; }),
        text: byC[c].map(function (r) { return r.name; }), marker: { size: 10, color: X.campaignColour[c], line: { width: 1, color: X.tok("surface") } },
        hovertemplate: "%{text}<br>" + ui.sx + "=%{x:.4g}<br>" + ui.sy + "=%{y:.4g}<extra></extra>" };
    }), { height: 480, xaxis: { title: { text: X.label(ui.sx) } }, yaxis: { title: { text: X.label(ui.sy) } } });
  };

  window.XV = V; window.XUI = ui; window.XMETRICS = metrics; window.XTESTROWS = testRows; window.XGPU = gpuShort;
})();

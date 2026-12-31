/* Hub detail views (lazily loaded data): curves, per-slice, runs table; then boot. */
(function () {
  "use strict";
  var X = window.X, IX = window.XINDEX, V = window.XV, ui = window.XUI, metrics = window.XMETRICS, gpuShort = window.XGPU;

  function ema(ys, a) {
    if (!a) return ys;
    var out = [], s = null;
    ys.forEach(function (y) { if (y != null) s = s == null ? y : a * s + (1 - a) * y; out.push(y == null ? null : s); });
    return out;
  }

  /* ---------- training curves ---------- */
  V.curves = function () {
    if (!X.absent("curves", X.runsShown().some(function (r) { return r.has_curves; }) ? null : "No run shown wrote training or validation metrics.")) return;
    var picked = X.state.picked.filter(function (id) { return X.runs[id] && X.runs[id].has_curves; });
    var add = X.runsShown().filter(function (r) { return r.has_curves && picked.indexOf(r.id) < 0; });
    var pending = picked.length, data = {};
    var draw = function () {
      var tk = new Set(), vk = new Set();
      picked.forEach(function (id) { var d = data[id] || {}; Object.keys(d.train || {}).forEach(function (k) { tk.add(k); }); Object.keys(d.val || {}).forEach(function (k) { vk.add(k); }); });
      tk.delete("iteration"); vk.delete("iteration");
      var tl = Array.from(tk).sort(), vl = Array.from(vk).sort();
      if (tl.length && tl.indexOf(ui.trainM) < 0) ui.trainM = tl.indexOf("loss") >= 0 ? "loss" : tl[0];
      if (vl.length && vl.indexOf(ui.valM) < 0) ui.valM = vl.indexOf(X.state.metric) >= 0 ? X.state.metric : X.PREFERRED.find(function (k) { return vl.indexOf(k) >= 0; }) ||
        vl.find(function (k) { return /(^|_)psnr(_mean)?$/.test(k) && !/^(zf|t0)_|measmaps/.test(k); }) || vl.find(X.better) || vl[0];
      ctl("x-cv-ctl",
        "<label>Add run " + X.select([["", "choose…"]].concat(add.map(function (r) { return [r.id, r.campaign + " / " + r.label]; })), "", "id='x-cv-add'") + "</label>" +
        "<label>Train " + X.select(X.metricOpts(tl), ui.trainM, "id='x-cv-t'") + "</label><label>Validation " + X.select(X.metricOpts(vl), ui.valM, "id='x-cv-v'") + "</label>" +
        "<label>Smoothing <input type='range' min='0' max='0.95' step='0.05' value='" + ui.smooth + "' id='x-cv-s'></label>" +
        "<label><input type='checkbox' id='x-cv-log'" + (ui.logy ? " checked" : "") + "> log y</label>" +
        "<div class='x-chips'>" + picked.map(function (id) { return "<button type='button' data-unpick='" + X.esc(id) + "'>" + X.esc(X.runs[id].label) + " ✕</button>"; }).join("") + "</div>",
        function (n) {
          n.querySelector("#x-cv-add").onchange = function (e) { if (e.target.value) X.togglePick(e.target.value, true); };
          n.querySelector("#x-cv-t").onchange = function (e) { ui.trainM = e.target.value; draw(); };
          n.querySelector("#x-cv-v").onchange = function (e) { ui.valM = e.target.value; draw(); };
          n.querySelector("#x-cv-s").onchange = function (e) { ui.smooth = +e.target.value; draw(); };
          n.querySelector("#x-cv-log").onchange = function (e) { ui.logy = e.target.checked; draw(); };
          n.querySelectorAll("[data-unpick]").forEach(function (b) { b.onclick = function () { X.togglePick(b.dataset.unpick, false); }; });
        });
      var yt = ui.logy ? "log" : "linear";
      X.plot("x-cv-train", picked.filter(function (id) { return data[id] && data[id].train && data[id].train[ui.trainM]; }).map(function (id, i) {
        var d = data[id].train;
        return { type: "scatter", mode: "lines", name: X.runs[id].label, x: d.iteration, y: ema(d[ui.trainM], ui.smooth), line: { color: X.colour(i), width: 1.6 } };
      }), { height: 380, showlegend: picked.length > 1, title: { text: "Training, " + X.name(ui.trainM), font: { size: 13 } }, xaxis: { title: { text: "Iteration" } }, yaxis: { type: yt } });
      var dir = X.better(ui.valM);
      X.plot("x-cv-val", picked.filter(function (id) { return data[id] && data[id].val && data[id].val[ui.valM]; }).flatMap(function (id, i) {
        var d = data[id].val, ys = d[ui.valM], bi = -1;
        ys.forEach(function (y, j) { if (y != null && (bi < 0 || (dir === "lower" ? y < ys[bi] : y > ys[bi]))) bi = j; });
        var line = { type: "scatter", mode: "lines+markers", name: X.runs[id].label, x: d.iteration, y: ys, line: { color: X.colour(i) }, marker: { size: 4 } };
        return dir && bi >= 0 ? [line, { type: "scatter", mode: "markers", showlegend: false, x: [d.iteration[bi]], y: [ys[bi]], hovertemplate: "best %{y:.5g} @ %{x}<extra></extra>",
          marker: { symbol: "star", size: 14, color: X.colour(i), line: { width: 1, color: X.tok("ink") } } }] : [line];
      }), { height: 380, showlegend: picked.length > 1, title: { text: "Validation, " + (ui.valM ? X.label(ui.valM) : "") + (dir ? " (★ best)" : ""), font: { size: 13 } }, xaxis: { title: { text: "Iteration" } }, yaxis: { type: yt } });
    };
    if (!picked.length) {
      draw();
      document.getElementById("x-cv-train").innerHTML = "<p class='empty'>No runs picked. Tick runs in the leaderboard or the runs table, or add one above.</p>";
      document.getElementById("x-cv-val").innerHTML = "";
      return;
    }
    picked.forEach(function (id) { X.load(X.runs[id].key, function (d) { data[id] = d; if (--pending === 0) draw(); }); });
  };
  var ctl = function (id, html, bind) { var n = document.getElementById(id); n.innerHTML = html; bind(n); };

  /* ---------- per-slice ---------- */
  V.slices = function () {
    var rows = window.XTESTROWS().filter(function (r) { return r._t.has_slices; });
    if (!X.absent("slices", rows.length ? null : "No run shown wrote per-slice test metrics.")) return;
    var keyOf = function (r) { return r._t.key; }, byKey = {};
    rows.forEach(function (r) { byKey[keyOf(r)] = r; });
    if (!byKey[ui.slA]) ui.slA = rows.length ? keyOf(rows[0]) : null;
    if (ui.slB && !byKey[ui.slB]) ui.slB = "";
    var opts = rows.map(function (r) { return [keyOf(r), r.name]; });
    if (!ui.slM) ui.slM = X.state.metric;
    ctl("x-sl-ctl", "<label>Test row " + X.select(opts, ui.slA, "id='x-sl-a'") + "</label><label>Compare with " + X.select([["", "none"]].concat(opts), ui.slB, "id='x-sl-b'") + "</label>" +
      "<label>Metric " + X.select(X.metricOpts(metrics), ui.slM, "id='x-sl-m'") + "</label>", function (n) {
      n.querySelector("#x-sl-a").onchange = function (e) { ui.slA = e.target.value; V.slices(); };
      n.querySelector("#x-sl-b").onchange = function (e) { ui.slB = e.target.value; V.slices(); };
      n.querySelector("#x-sl-m").onchange = function (e) { ui.slM = e.target.value; V.slices(); }; });
    if (!ui.slA) return X.plot("x-sl-chart", [], {});
    X.load(ui.slA, function (A) {
      var go = function (B) {
        var m = ui.slM, img = document.getElementById("x-sl-img"), node = document.getElementById("x-sl-chart");
        if (!A || !A[m]) return X.plot("x-sl-chart", [], {});
        var id = function (d, i) { return d.subject_id[i] + "/" + d.contrast[i] + "/" + d.slice_index[i]; };
        var txt = A[m].map(function (_, i) { return id(A, i); }), traces;
        if (B && B[m]) {
          var bi = {}; B[m].forEach(function (_, i) { bi[id(B, i)] = i; });
          var idx = txt.map(function (k, i) { return [i, bi[k]]; }).filter(function (p) { return p[1] != null; });
          var contrasts = Array.from(new Set(idx.map(function (p) { return A.contrast[p[0]]; })));
          var all = idx.map(function (p) { return A[m][p[0]]; }).concat(idx.map(function (p) { return B[m][p[1]]; })).filter(function (v) { return v != null; });
          var lo = Math.min.apply(null, all), hi = Math.max.apply(null, all);
          traces = contrasts.map(function (c, ci) {
            var s = idx.filter(function (p) { return A.contrast[p[0]] === c; });
            return { type: "scatter", mode: "markers", name: c, x: s.map(function (p) { return B[m][p[1]]; }), y: s.map(function (p) { return A[m][p[0]]; }),
              text: s.map(function (p) { return txt[p[0]]; }), customdata: s.map(function (p) { return [A.image ? A.image[p[0]] : null, B.image ? B.image[p[1]] : null]; }),
              marker: { color: X.colour(ci), size: 6, opacity: 0.75 }, hovertemplate: "%{text}<br>%{y:.4g} against %{x:.4g}<extra></extra>" };
          }).concat([{ type: "scatter", mode: "lines", x: [lo, hi], y: [lo, hi], showlegend: false, hoverinfo: "skip", line: { dash: "dot", color: X.tok("muted") } }]);
          X.plot("x-sl-chart", traces, { height: 480, xaxis: { title: { text: "Compared with: " + byKey[ui.slB].name } }, yaxis: { title: { text: byKey[ui.slA].name } },
            title: { text: X.label(m) + " per slice (" + idx.length + " paired)", font: { size: 13 } } });
        } else {
          var contrasts1 = Array.from(new Set(A.contrast));
          traces = contrasts1.map(function (c, ci) {
            var s = A[m].map(function (_, i) { return i; }).filter(function (i) { return A.contrast[i] === c; });
            return { type: "box", name: c, boxpoints: "all", jitter: 0.5, pointpos: 0, y: s.map(function (i) { return A[m][i]; }), x: s.map(function (i) { return "slice " + A.slice_index[i]; }),
              text: s.map(function (i) { return txt[i]; }), customdata: s.map(function (i) { return [A.image ? A.image[i] : null, null]; }),
              marker: { color: X.colour(ci), size: 4 }, hovertemplate: "%{text}<br>%{y:.4g}<extra></extra>" };
          });
          X.plot("x-sl-chart", traces, { height: 480, boxmode: "group", yaxis: { title: { text: X.label(m) } },
            xaxis: { categoryorder: "array", categoryarray: Array.from(new Set(A.slice_index)).sort(function (a, b) { return a - b; }).map(function (s) { return "slice " + s; }) },
            title: { text: X.label(m) + " by slice index and contrast", font: { size: 13 } } });
        }
        if (node.removeAllListeners) node.removeAllListeners("plotly_click");
        node.on && node.on("plotly_click", function (ev) {
          var p = ev.points[0], cd = p.customdata || [];
          img.innerHTML = cd.filter(Boolean).length ? cd.map(function (src, j) {
            src = X.u(src);
            return src ? "<figure><a href='" + X.esc(src) + "'><img src='" + X.esc(src) + "' alt='slice " + X.esc(p.text) + "'></a><figcaption>" + (j ? "B: " : "A: ") + X.esc(p.text) + "</figcaption></figure>" : ""; }).join("")
            : "<p class='empty'>No slice PNG was rendered for this point.</p>";
        });
      };
      if (ui.slB) X.load(ui.slB, go); else go(null);
    });
  };

  /* ---------- runs table ---------- */
  V.runs = function () {
    var statuses = Array.from(new Set(IX.runs.map(function (r) { return r.status.split(" (")[0]; }))).sort();
    var n = document.getElementById("x-rn-ctl");
    if (!n.firstChild) {
      n.innerHTML = "<label>Search <input type='search' id='x-rn-q' placeholder='name, error, host…'></label><label>Status " +
        X.select([["", "any"]].concat(statuses), ui.rnS, "id='x-rn-s'") + "</label><span class='meta' id='x-rn-note'></span>";
      n.querySelector("#x-rn-q").oninput = function (e) { ui.rnQ = e.target.value.toLowerCase(); V.runs(); };
      n.querySelector("#x-rn-s").onchange = function (e) { ui.rnS = e.target.value; V.runs(); };
    }
    var ntest = {}; IX.tests.forEach(function (t) { ntest[t.run] = (ntest[t.run] || 0) + 1; });
    var rows = X.runsShown().filter(function (r) {
      if (ui.rnS && r.status.split(" (")[0] !== ui.rnS) return false;
      return !ui.rnQ || JSON.stringify(r).toLowerCase().indexOf(ui.rnQ) >= 0;
    }).map(function (r) { return Object.assign({}, r, { gpu_s: gpuShort(r.gpu), tests: ntest[r.id] || 0 }); });
    var cls = function (s) { return s === "success" ? "ok" : s === "failed" ? "bad" : "meta"; };
    var fixed = X.lift((X.page.campaign ? [] : [{ key: "campaign", label: "Campaign" }]).concat([{ key: "gpu_s", label: "GPU" }, { key: "R", label: "R", num: true }, { key: "pattern", label: "Pattern" },
      { key: "model", label: "Model" }, { key: "strategy", label: "Strategy" }, { key: "params", label: "Parameters", num: true }, { key: "host", label: "Host" }, { key: "sha", label: "Code" }]), rows);
    n.querySelector("#x-rn-note").textContent = rows.length + " runs. " + (fixed.note ? "Every run: " + fixed.note + "." : "");
    X.table("x-rn-table", [
      { key: "name", label: "Run", fmt: function (r) { return X.runLink(r, X.short(r)) + (r.dir ? " <a class='meta' href='" + X.esc(X.u(r.dir)) + "'>folder</a>" : ""); } },
      { key: "status", label: "Status", fmt: function (r) { return "<span class='tag " + cls(r.status) + "' title='" + X.esc(r.error || "") + "'>" + X.esc(r.status) + "</span>"; } },
      { key: "error_type", label: "Error", fmt: function (r) { return r.error ? "<span title='" + X.esc(r.error) + "'>" + X.esc(r.error_type || "") + ": " + X.esc(r.error.slice(0, 60)) + "</span>" : ""; } },
      { key: "duration_h", label: "Hours", num: true, fmt: function (r) { return r.duration_h == null ? "" : r.duration_h.toFixed(1); } }, { key: "tests", label: "Tests", num: true },
      { key: "started", label: "Started", fmt: function (r) { return X.esc((r.started || "").slice(0, 16).replace("T", " ")); } },
    ].concat(fixed.cols), rows, { sortKey: X.page.campaign ? "name" : "campaign", asc: true, pick: function (r) { return r.id; }, max: 1000 });
  };

  /* ---------- boot ---------- */
  // View -> the container that says the page holds it.
  var HOST = { strip: "x-strip", overview: "x-tiles", purpose: "x-cp-purpose", result: "x-rs-chart", design: "x-cp-design", leaderboard: "x-lb-chart",
    bands: "x-band-chart", sweep: "x-sw-chart", scatter: "x-sc-chart", curves: "x-cv-train", slices: "x-sl-chart", figwall: "x-cp-figs",
    runs: "x-rn-table", run: "x-run-facts", runresult: "x-rr-table" };
  X.on(function (why) {
    var all = Object.keys(HOST);
    var only = why === "picked" ? ["strip", "curves", "leaderboard", "runs"] : why === "metric" ? ["strip", "result", "leaderboard", "sweep", "curves", "slices"] : all;
    only.forEach(function (k) {
      if (!V[k] || !document.getElementById(HOST[k])) return;
      try { V[k](); } catch (e) { X.fail(e, k); }
    });
  });
  document.addEventListener("DOMContentLoaded", function () {
    var m = X.state.metric, dir = X.better(m);
    if (X.page.run) { X.state.picked = [X.page.run]; X.emit("init"); return; }
    X.state.picked = X.testsShown().filter(function (t) { return t.metrics[m] != null && X.runs[t.run].has_curves; })
      .sort(function (a, b) { return dir === "lower" ? a.metrics[m] - b.metrics[m] : b.metrics[m] - a.metrics[m]; })
      .slice(0, 3).map(function (t) { return t.run; });
    if (!X.state.picked.length && X.page.campaign) {
      var base = (IX.campaigns[X.page.campaign] || {}).baselines || [];
      X.state.picked = X.runsShown().filter(function (r) { return r.has_curves; })
        .sort(function (a, b) { return base.indexOf(b.id) - base.indexOf(a.id); }).slice(0, 3).map(function (r) { return r.id; });
    }
    X.emit("init");
  });
})();

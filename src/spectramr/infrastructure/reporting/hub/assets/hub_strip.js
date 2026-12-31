/* Campaign strip: every campaign drawn as a 1-D sampling mask, one line per run.
   Up = tested (height = test score), down = crashed, faint = finished untested, hollow = never written. */
(function () {
  "use strict";
  var X = window.X, IX = window.XINDEX, V = window.XV;
  var SLOT = 16, ROW = 60, AXIS = 42, UP = 38, DOWN = 14;

  function scoreScale(tests, m) {
    var vals = tests.map(function (t) { return t.metrics[m]; }).filter(function (v) { return v != null; });
    var lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals), low = X.better(m) === "lower";
    return function (v) {
      if (v == null || !vals.length) return null;
      var f = hi > lo ? (v - lo) / (hi - lo) : 1;
      return 0.25 + 0.75 * (low ? 1 - f : f);
    };
  }

  function bestTest(tests) {
    var by = {};
    tests.forEach(function (t) { by[t.run] = by[t.run] || t; });
    return by;
  }

  function lineFor(r, t, scale, m) {
    var st = r.status.split(" (")[0], v = t ? t.metrics[m] : null, h = scale(v);
    if (h != null) return { kind: "tested", y1: AXIS - UP * h, y2: AXIS, tip: r.label + "\n" + X.label(m) + " " + X.fmt(v) };
    if (st === "failed") return { kind: "failed", y1: AXIS, y2: AXIS + DOWN, tip: r.label + "\ncrashed: " + (r.error || r.error_type || "see run summary") };
    if (st === "not on disk") return { kind: "missing", tip: r.label + "\nlisted by the campaign, never written (" + r.status.slice(13, -1) + ")" };
    return { kind: "untested", y1: AXIS - UP, y2: AXIS, tip: r.label + "\n" + st + ", no test score in this inference folder" };
  }

  function order(a, b, m) {
    var rank = { tested: 0, untested: 1, failed: 2, missing: 3 };
    if (a.l.kind !== b.l.kind) return rank[a.l.kind] - rank[b.l.kind];
    if (a.l.kind !== "tested") return a.r.label < b.r.label ? -1 : 1;
    var d = a.t.metrics[m] - b.t.metrics[m];
    return X.better(m) === "lower" ? d : -d;
  }

  // How the arms came out against their baselines, from the paired test.
  function tally(c, m) {
    var by = ((IX.campaigns || {})[c] || {}).tally || {}, t = (by[X.folder(by)] || {})[m];
    if (X.page.campaign) return "";
    return "<span class='x-tally'>" + (t ? ["better", "worse", "unclear"].map(function (o) {
      return "<span class='x-" + o + "'>" + X.MARK[o] + " " + t[o] + " " + o + "</span>"; }).join("") : "<span class='meta'>no paired result</span>") + "</span>";
  }

  V.strip = function () {
    var host = document.getElementById("x-strip"), m = X.state.metric;
    var runs = X.runsShown(), tests = X.testsShown(), scale = scoreScale(tests, m), tBy = bestTest(tests);
    var camps = Array.from(new Set(runs.map(function (r) { return r.campaign; }))).sort();
    if (!camps.length) { host.innerHTML = "<p class='x-empty'>No campaign matches the filters. Tick a campaign or show archived campaigns.</p>"; return; }
    var rows = camps.map(function (c) {
      var items = runs.filter(function (r) { return r.campaign === c; }).map(function (r) {
        var t = tBy[r.id]; return { r: r, t: t, l: lineFor(r, t, scale, m) }; });
      items.sort(function (a, b) { return order(a, b, m); });
      var n = function (k) { return items.filter(function (i) { return i.l.kind === k; }).length; };
      var meta = n("tested") + " of " + items.length + " tested" + (n("failed") ? ", " + n("failed") + " crashed" : "") +
        (n("missing") ? ", " + n("missing") + " never written" : "");
      var w = Math.max(items.length * SLOT + 8, 60);
      var svg = items.map(function (it, i) {
        var x = 4 + i * SLOT + SLOT / 2, picked = X.state.picked.indexOf(it.r.id) >= 0;
        var cls = "x-ln x-" + it.l.kind + (picked ? " x-picked" : "");
        var mark = it.l.kind === "missing"
          ? "<circle cx='" + x + "' cy='" + (AXIS - 4) + "' r='2.6'/>"
          : "<line x1='" + x + "' x2='" + x + "' y1='" + it.l.y1.toFixed(1) + "' y2='" + it.l.y2 + "'/>";
        return "<g class='" + cls + "' data-run='" + X.esc(it.r.id) + "' tabindex='0' role='button' aria-pressed='" + picked + "'>" +
          "<title>" + X.esc(it.l.tip + (it.r.has_curves ? "\nClick to overlay its training curves" : "")) + "</title>" +
          "<rect x='" + (x - SLOT / 2) + "' y='0' width='" + SLOT + "' height='" + ROW + "'/>" + mark + "</g>";
      }).join("");
      var href = X.page.campaign ? null : X.campaignHref(c);
      var title = href ? "<a href='" + X.esc(href) + "'>" + X.esc(c) + "</a>" : X.esc(c);
      return "<div class='x-strip-row'><div class='x-strip-name'><b>" + title + "</b><span>" + X.esc(meta) + "</span></div>" + tally(c, m) +
        "<svg class='x-strip-svg' width='" + w + "' height='" + ROW + "' viewBox='0 0 " + w + " " + ROW + "' role='img' aria-label='" + X.esc(c + ": " + meta) + "'>" +
        "<line class='x-axis' x1='0' x2='" + w + "' y1='" + AXIS + "' y2='" + AXIS + "'/>" + svg + "</svg></div>";
    }).join("");
    host.innerHTML = rows + "<p class='x-strip-key'>Each line is one run. " + (m ? "Taller lines scored better on " + X.esc(X.label(m)) + ". " : "") +
      "Lines below the axis crashed, faint lines finished without a test score, and hollow dots are arms the campaign lists but never wrote." +
      " Click a run to overlay its training curves.</p>";
    host.querySelectorAll("g[data-run]").forEach(function (g) {
      var go = function () { var id = g.dataset.run; X.togglePick(id, X.state.picked.indexOf(id) < 0); };
      g.addEventListener("click", go);
      g.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
    });
  };
})();

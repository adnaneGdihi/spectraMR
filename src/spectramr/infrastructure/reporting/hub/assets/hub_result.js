/* Each arm against its baseline: the campaign verdict, the all-metric scorecard, and one run's table.
   Data: _hub_data/p<i>.js, {folder: {rows, skipped, caveats}} from hub/paired.py. */
(function () {
  "use strict";
  var X = window.X, IX = window.XINDEX, V = window.XV;
  X.MARK = { better: "▲", worse: "▼", unclear: "○" };
  var WORDS = { better: "better", worse: "worse", unclear: "no clear difference" };
  var TOKEN = { better: "good", worse: "bad", unclear: "muted" };
  var FAMILIES = [["headline", "headline metrics"], ["quality", "image quality"], ["repetition", "bias and variance"], ["band", "k-space bands"], ["null space", "coil null space"], ["all", "all metrics"]];
  var ui = { family: "headline" };

  // The paired result follows the folder filter; "all" and "newest" mix folders, so it reads one.
  X.folder = function (by) {
    var keys = Object.keys(by).sort();
    return by[X.state.variant] ? X.state.variant : keys.indexOf("inference") >= 0 ? "inference" : X.state.variant === "all" || X.state.variant === "newest" ? keys[keys.length - 1] : null;
  };
  function meta(c) { return (IX.campaigns || {})[c] || {}; }
  function armName(id) { return X.runs[id] ? X.short(X.runs[id]) : id; }
  function scaled(r) { return /^1\//.test(r.scale) ? ", compared as 1/N (lower is better)" : ""; }
  function interval(r) { return r.low == null ? "" : X.signed(r.low) + " to " + X.signed(r.high); }
  function pText(p) { return p == null ? "" : p < 0.001 ? "p < 0.001" : "p = " + p.toFixed(3); }
  function plural(n, one, many) { return n + " " + (n === 1 ? one : many); }
  // A metric where lower is better ranks its most negative difference first.
  function gain(r) { return (/^1\//.test(r.scale) || X.better(r.metric) === "lower" ? -1 : 1) * r.diff; }

  function verdict(rows, base) {
    var n = { better: 0, worse: 0, unclear: 0 }, m = rows[0].metric;
    rows.forEach(function (r) { n[r.outcome]++; });
    var out = "On " + X.name(m) + ", " + (n.better ? plural(n.better, "arm scores", "arms score") : "no arm scores") + " better than " + (base || (n.better > 1 ? "their own baselines" : "its own baseline")) +
      (n.worse ? ", " + n.worse + (n.worse === 1 ? " scores" : " score") + " worse" : "") + (n.unclear ? ", " + n.unclear + (n.unclear === 1 ? " shows" : " show") + " no clear difference" : "") + ".";
    var top = rows.filter(function (r) { return r.outcome === "better"; }).sort(function (a, b) { return gain(b) - gain(a); })[0];
    return out + (top ? " The largest gain is " + armName(top.run) + ", " + X.signed(top.diff) + " (95% interval " + interval(top) + ")." : "");
  }

  function forest(id, rows) {
    rows = rows.filter(function (r) { return r.diff != null && r.low != null; }).sort(function (a, b) { return gain(b) - gain(a); });
    if (!rows.length) { X.plot(id, [], {}); return; }
    var m = rows[0].metric, low = /^1\//.test(rows[0].scale) || X.better(m) === "lower";
    var traces = ["better", "worse", "unclear"].map(function (o) {
      var s = rows.filter(function (r) { return r.outcome === o; }), c = X.tok(TOKEN[o]);
      return { type: "scatter", mode: "markers", name: WORDS[o], x: s.map(function (r) { return r.diff; }), y: s.map(function (r) { return r.run; }),
        error_x: { type: "data", symmetric: false, array: s.map(function (r) { return r.high - r.diff; }), arrayminus: s.map(function (r) { return r.diff - r.low; }), color: c, thickness: 2, width: 0 },
        marker: { size: 10, color: o === "unclear" ? X.tok("page") : c, symbol: { better: "triangle-up", worse: "triangle-down", unclear: "circle" }[o], line: { width: 2, color: c } },
        customdata: s.map(function (r) { return [armName(r.run), interval(r), pText(r.p_holm), r.n_subjects, armName(r.ref)]; }),
        hovertemplate: "%{customdata[0]}<br>%{x:+.4g} against %{customdata[4]}<br>95% interval %{customdata[1]}<br>%{customdata[2]} (Holm), %{customdata[3]} subjects<extra></extra>" };
    }).filter(function (t) { return t.x.length; });
    X.plot(id, traces, { height: 130 + 24 * rows.length, margin: { l: 10, r: 20, t: 40, b: 50 }, legend: { orientation: "h", x: 0, y: 1, yanchor: "bottom" },
      shapes: [{ type: "line", x0: 0, x1: 0, yref: "paper", y0: 0, y1: 1, line: { color: X.tok("ink-2"), width: 1.5 } }],
      yaxis: { type: "category", automargin: true, categoryorder: "array", categoryarray: rows.map(function (r) { return r.run; }).reverse(),
        tickmode: "array", tickvals: rows.map(function (r) { return r.run; }), ticktext: rows.map(function (r) { return armName(r.run); }) },
      xaxis: { title: { text: "Difference in " + X.name(m) + scaled(rows[0]) + (low ? ", left is better" : ", right is better") } } });
  }

  function scorecard(rows) {
    var have = Array.from(new Set(rows.map(function (r) { return r.metric; }))).sort(), cell = {};
    var fams = FAMILIES.filter(function (f) { return pickMetrics(have, f[0]).length; });
    if (!fams.some(function (f) { return f[0] === ui.family; })) ui.family = fams[0][0];
    rows.forEach(function (r) { cell[r.run + "|" + r.metric] = r; });
    var arms = Array.from(new Set(rows.map(function (r) { return r.run; }))).sort(function (a, b) {
      var x = cell[a + "|" + X.state.metric], y = cell[b + "|" + X.state.metric];
      return x && y ? gain(y) - gain(x) : x ? -1 : y ? 1 : 0;
    });
    var diff = function (a, m) { var r = cell[a + "|" + m]; return r ? r.diff : null; }, scale = {};
    var ms = X.distinct(pickMetrics(have, ui.family), arms, diff), ctl = document.getElementById("x-rs-card-ctl");
    ctl.innerHTML = "<label>Show " + X.select(fams, ui.family, "id='x-rs-fam'") + "</label><span class='meta'>▲ better, ▼ worse, ○ no clear difference. Click a heading to chart that metric.</span>";
    ctl.querySelector("#x-rs-fam").onchange = function (e) { ui.family = e.target.value; V.result(); };
    ms.forEach(function (m) { scale[m] = X.scale(arms.map(function (a) { return diff(a, m); }), 3); });
    var node = document.getElementById("x-rs-card");
    node.innerHTML = "<table class='tbl x-card'><thead><tr><th scope='col'>Arm</th>" + ms.map(function (m) {
      return "<th scope='col' class='num'><button type='button' data-m='" + X.esc(m) + "' aria-pressed='" + (m === X.state.metric) + "' title='" + X.esc(m) + "'>" + X.esc(X.label(m) + scale[m].suffix) + "</button></th>"; }).join("") +
      "</tr></thead><tbody>" + arms.map(function (a) {
        return "<tr><td title='" + X.esc((X.runs[a] || {}).name) + "'>" + X.runLink(X.runs[a], armName(a)) + "</td>" + ms.map(function (m) {
          var r = cell[a + "|" + m];
          return r ? "<td class='num x-" + r.outcome + "' title='" + X.esc("95% interval " + interval(r) + ", " + pText(r.p_holm) + " (Holm), " + r.n_subjects + " subjects" + scaled(r)) + "'>" +
            X.MARK[r.outcome] + " " + X.esc(scale[m].signed(r.diff)) + "</td>" : "<td class='num meta'>not scored</td>"; }).join("") + "</tr>";
      }).join("") + "</tbody></table>";
    node.querySelectorAll("[data-m]").forEach(function (b) { b.onclick = function () { X.state.metric = b.dataset.m; X.emit("metric"); }; });
  }
  function pickMetrics(have, family) {
    if (family === "all") return have;
    if (family === "headline") return (IX.headline || []).filter(function (m) { return have.indexOf(m) >= 0; });
    return have.filter(function (m) { return X.spec(m).family === family; });
  }

  function notes(res, folder, rows) {
    var n = rows.map(function (r) { return r.n_subjects; }), lo = Math.min.apply(null, n), hi = Math.max.apply(null, n);
    var out = "From the " + folder + " folder. Slices are paired with the baseline's and averaged within each of " + (lo === hi ? lo : lo + " to " + hi) +
      " subjects. Intervals are 95% bootstrap intervals over subjects; an arm counts as better or worse when its paired t-test stays below 0.05 after Holm correction. They do not cover variation between training seeds.";
    var c = Object.keys(res.caveats).map(function (id) { return "<li>" + X.esc(armName(id) + " was " + res.caveats[id].join(" and ")) + "</li>"; });
    return X.esc(out) + (c.length ? "<details class='x-notes'><summary>" + plural(c.length, "arm differs", "arms differ") + " from the baseline in checkpoint step or sampling</summary><ul>" + c.join("") + "</ul></details>" : "");
  }
  function skippedText(res) {
    return res.skipped.length ? " Not compared: " + res.skipped.map(function (s) { return armName(s.run) + " (" + s.reason + ")"; }).join("; ") + "." : "";
  }

  // Loads the campaign's comparisons and hands over the folder the filter selects.
  function withResult(campaign, section, none, cb) {
    var m = meta(campaign);
    if (!(m.baselines || []).length) return X.absent(section, "No arm of this campaign is marked as the baseline, so nothing can be paired.");
    if (!m.paired) return X.absent(section, none);
    X.load(m.paired, function (by) {
      var f = by && X.folder(by);
      if (!f) return X.absent(section, "No arm was compared with its baseline in the " + X.esc(X.state.variant) + " folder.");
      cb(by, f, m);
    });
  }

  V.result = function () {
    withResult(X.page.campaign, "result", "No arm has a test score to pair with the baseline yet.", function (by, folder, m) {
      var res = by[folder], have = Array.from(new Set(res.rows.map(function (r) { return r.metric; }))).sort();
      if (!have.length) return X.absent("result", X.esc(skippedText(res).trim()));
      X.absent("result", null);
      var ctl = document.getElementById("x-rs-ctl"), shown = have.indexOf(X.state.metric) >= 0;
      ctl.innerHTML = "<label>Metric " + X.select((shown ? [] : [[X.state.metric, X.label(X.state.metric)]]).concat(X.metricOpts(have)), X.state.metric, "id='x-rs-m'") + "</label>";
      ctl.querySelector("#x-rs-m").onchange = function (e) { X.state.metric = e.target.value; X.emit("metric"); };
      var rows = res.rows.filter(function (r) { return r.metric === X.state.metric; });
      var base = m.baselines.length === 1 ? armName(m.baselines[0]) : null;
      document.getElementById("x-rs-verdict").textContent = rows.length ? verdict(rows, base) : X.name(X.state.metric) + " was not compared. Pick a metric both sides scored.";
      forest("x-rs-chart", rows);
      document.getElementById("x-rs-note").innerHTML = X.esc(skippedText(res).trim()) + " " + notes(res, folder, rows.length ? rows : res.rows);
      scorecard(res.rows);
    });
  };

  V.runresult = function () {
    var id = X.page.run, r = X.runs[id], ref = (meta(r.campaign).ref || {})[id];
    if (ref === id) return X.absent("run-result", "This run is the baseline the campaign's other arms are read against.");
    withResult(r.campaign, "run-result", "This run has no test score to pair with its baseline.", function (by) {
      var folders = Object.keys(by).filter(function (f) { return by[f].rows.some(function (x) { return x.run === id; }); }).sort();
      if (!folders.length) {
        var why = Object.keys(by).reduce(function (s, f) { var k = by[f].skipped.find(function (x) { return x.run === id; }); return k ? k.reason : s; }, null);
        return X.absent("run-result", why ? "Not compared: " + X.esc(why) + "." : "This run has no test score to pair with its baseline.");
      }
      X.absent("run-result", null);
      var f = ui.runFolder = folders.indexOf(ui.runFolder) >= 0 ? ui.runFolder : folders.indexOf("inference") >= 0 ? "inference" : folders[folders.length - 1];
      var ctl = document.getElementById("x-rr-ctl");
      ctl.innerHTML = "<label>Inference folder " + X.select(folders, f, "id='x-rr-f'") + "</label>";
      ctl.querySelector("#x-rr-f").onchange = function (e) { ui.runFolder = e.target.value; V.runresult(); };
      var rows = by[f].rows.filter(function (x) { return x.run === id; }), head = IX.headline || [];
      rows.forEach(function (x) { var i = head.indexOf(x.metric); x._o = (i < 0 ? 99 : i) + X.name(x.metric); });
      rows.sort(function (a, b) { return parseInt(a._o, 10) - parseInt(b._o, 10) || (a._o < b._o ? -1 : 1); });
      var kept = X.distinct(rows.map(function (x) { return x.metric; }), ["mean", "ref_mean", "diff"], function (k, m) { return rows.find(function (x) { return x.metric === m; })[k]; });
      rows = rows.filter(function (x) { return kept.indexOf(x.metric) >= 0; });
      document.getElementById("x-rr-table").innerHTML = "<table class='tbl x-card'><thead><tr><th scope='col'>Metric</th><th scope='col' class='num'>This run</th><th scope='col' class='num'>" +
        X.esc(armName(ref)) + "</th><th scope='col' class='num'>Difference</th><th scope='col' class='num'>95% interval</th><th scope='col'>Result</th></tr></thead><tbody>" +
        rows.map(function (x) {
          var sc = X.scale([x.mean, x.ref_mean], 5);
          return "<tr><td title='" + X.esc(x.metric) + "'>" + X.esc(X.label(x.metric) + sc.suffix) + scaled(x) + "</td><td class='num'>" + sc.f(x.mean) + "</td><td class='num'>" + sc.f(x.ref_mean) + "</td><td class='num'>" +
            sc.signed(x.diff) + "</td><td class='num'>" + (x.low == null ? "" : sc.signed(x.low) + " to " + sc.signed(x.high)) + "</td><td class='x-" + x.outcome + "' title='" + X.esc(pText(x.p_holm) + " after Holm correction") + "'>" + X.MARK[x.outcome] + " " + WORDS[x.outcome] + "</td></tr>";
        }).join("") + "</tbody></table>";
      document.getElementById("x-rr-note").innerHTML = notes({ caveats: by[f].caveats[id] ? { [id]: by[f].caveats[id] } : {} }, f, rows);
    });
  };
})();

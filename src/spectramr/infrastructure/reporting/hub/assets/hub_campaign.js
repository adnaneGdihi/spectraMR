/* Campaign page views: what the campaign tests, its search space, and one figure across every arm. */
(function () {
  "use strict";
  var X = window.X, IX = window.XINDEX, V = window.XV;
  var MAX_LEVELS = 12;

  function meta() { return (IX.campaigns || {})[X.page.campaign] || {}; }
  function shortKey(k) { return k.split(".").slice(-2).join("."); }
  function axisKey(k) { var s = k.split(".").pop(); return s.length > 14 ? s.slice(0, 13) + "…" : s; }
  function show(v) { return v == null ? "" : typeof v === "number" ? X.fmt(v) : String(v); }
  function members() {
    var m = meta(), base = m.baselines || [];
    return X.runsShown().filter(function (r) { return r.dir; }).sort(function (a, b) {
      var ab = base.indexOf(a.id) >= 0, bb = base.indexOf(b.id) >= 0;
      return ab !== bb ? (ab ? -1 : 1) : a.label < b.label ? -1 : 1;
    });
  }

  V.purpose = function () {
    var m = meta(), runs = members(), ref = m.ref || {};
    var names = (m.baselines || []).map(function (id) { return X.runs[id] ? X.runs[id].label : id; });
    document.getElementById("x-cp-purpose").innerHTML =
      "<p class='x-summary'>" + X.esc(m.description || "This campaign has no description in its campaign_state.json.") + "</p>" +
      "<p class='meta'>" + (names.length ? "Baseline: " + X.esc(names.join(", ")) + ". " : "No arm is marked as the baseline. ") +
      (m.varied || []).length + " settings differ between arms" +
      (m.drift ? "; " + m.drift + " more differ only because the runs used different code versions and are not shown" : "") +
      ". The table reads them from each run's resolved config and marks the cells where an arm differs from its own baseline" +
      ((m.baselines || []).length > 1 ? ", the baseline it shares the most settings with" : "") + ".</p>" +
      armNotes(runs, m) + (X.mlflowExp(X.page.campaign) ? "<p class='x-links'><a href='" + X.esc(X.mlflowExp(X.page.campaign)) +
        "'>Compare these runs in MLflow</a> <span class='meta'>needs <code>mlflow ui</code> running; see the reports page</span></p>" : "");
    var tests = {};
    X.testsShown().forEach(function (t) { if (t.metrics[X.state.metric] != null) tests[t.run] = t.metrics[X.state.metric]; });
    var keys = m.varied || [];
    var head = "<th scope='col'>Arm</th><th scope='col'>Role</th><th scope='col' class='num'>" + X.esc(X.label(X.state.metric)) + "</th>" +
      keys.map(function (k) { return "<th scope='col' title='" + X.esc(k) + "'>" + X.esc(shortKey(k)) + "</th>"; }).join("");
    var body = runs.map(function (r) {
      var vals = (m.values || {})[r.id] || {}, base = ref[r.id], bv = base ? (m.values || {})[base] || {} : {};
      return "<tr" + ((m.baselines || []).indexOf(r.id) >= 0 ? " class='base'" : "") + "><td>" + X.runLink(r) + "</td><td>" + X.esc((m.roles || {})[r.id] || "") + "</td>" +
        "<td class='num'>" + X.esc(X.fmt(tests[r.id])) + "</td>" +
        keys.map(function (k) {
          var differs = base && r.id !== base && JSON.stringify(vals[k]) !== JSON.stringify(bv[k]);
          return "<td class='" + (differs ? "x-diff" : "") + "' title='" + X.esc(show(vals[k])) + "'>" + X.esc(show(vals[k])) + "</td>";
        }).join("") + "</tr>";
    }).join("");
    document.getElementById("x-cp-design").innerHTML = keys.length
      ? "<table class='tbl x-design'><thead><tr>" + head + "</tr></thead><tbody>" + body + "</tbody></table>"
      : "<p class='empty'>The arms share every setting, or fewer than two have a resolved config.</p>";
  };

  function armNotes(runs, m) {
    var items = runs.filter(function (r) { return (m.text || {})[r.id] && Object.keys(m.text[r.id]).length; }).map(function (r) {
      var t = m.text[r.id];
      return "<dt>" + X.runLink(r) + "</dt><dd>" + ["description", "hypothesis", "expected_outcome"].filter(function (k) { return t[k]; })
        .map(function (k) { return "<p><b>" + { description: "What", hypothesis: "Hypothesis", expected_outcome: "Expected" }[k] + ".</b> " + X.esc(t[k]) + "</p>"; }).join("") + "</dd>";
    });
    return items.length ? "<details class='x-notes'><summary>What each arm tests (" + items.length + ")</summary><dl>" + items.join("") + "</dl></details>" : "";
  }

  V.space = function () {
    var m = meta(), metric = X.state.metric, node = document.getElementById("x-cp-space");
    var rows = X.testsShown().filter(function (t) { return t.metrics[metric] != null; });
    var dims = [];
    ["R"].concat(m.varied || []).forEach(function (k) {
      var vals = rows.map(function (t) { return k === "R" ? X.runs[t.run].R : ((m.values || {})[t.run] || {})[k]; });
      var distinct = Array.from(new Set(vals.map(function (v) { return JSON.stringify(v); })));
      if (distinct.length < 2) return;
      if (vals.every(function (v) { return typeof v === "number"; })) {
        dims.push({ label: k === "R" ? "R" : axisKey(k), values: vals });
      } else if (distinct.length <= MAX_LEVELS) {
        var levels = distinct.sort();
        dims.push({ label: axisKey(k), values: vals.map(function (v) { return levels.indexOf(JSON.stringify(v)); }),
          tickvals: levels.map(function (_, i) { return i; }), ticktext: levels.map(function (l) { var s = show(JSON.parse(l)); return s.length > 18 ? s.slice(0, 17) + "…" : s; }) });
      }
    });
    document.getElementById("x-cp-space-ctl").innerHTML = "<span class='meta'>" + rows.length + " tested runs, " + dims.length +
      " varied settings with at most " + MAX_LEVELS + " values each. Colour and the last axis are " + X.esc(X.label(metric)) + ".</span>";
    if (!dims.length || rows.length < 2) { node.innerHTML = "<p class='empty'>Fewer than two tested runs differ in a setting, so there is no space to draw.</p>"; return; }
    var score = rows.map(function (t) { return t.metrics[metric]; });
    dims.push({ label: X.label(metric), values: score });
    var low = X.better(metric) === "lower";
    X.plot("x-cp-space", [{ type: "parcoords", dimensions: dims,
      line: { color: score, colorscale: [[0, X.tok("rule-strong")], [1, X.tok("accent")]], reversescale: low, showscale: false },
      labelfont: { color: X.tok("ink") }, tickfont: { color: X.tok("ink-2") }, rangefont: { color: X.tok("muted") } }],
      { height: 440, margin: { l: 60, r: 70, t: 70, b: 30 } });
  };

  V.figwall = function () {
    var runs = members().filter(function (r) { return (r.figs || []).length; });
    var ids = Array.from(new Set([].concat.apply([], runs.map(function (r) { return r.figs.map(function (f) { return f[0]; }); })))).sort();
    var ctl = document.getElementById("x-cp-figs-ctl"), wall = document.getElementById("x-cp-figs");
    if (!ids.length) { ctl.innerHTML = ""; wall.innerHTML = "<p class='empty'>No run in this campaign has end-of-run report figures.</p>"; return; }
    var ui = V._fig = V._fig && ids.indexOf(V._fig) >= 0 ? V._fig : (ids.indexOf("fig_1_2_learning_curves") >= 0 ? "fig_1_2_learning_curves" : ids[0]);
    ctl.innerHTML = "<label>Figure " + X.select(ids.map(function (i) { return [i, (IX.captions || {})[i] || i]; }), ui, "id='x-cp-fig'") + "</label>";
    ctl.querySelector("#x-cp-fig").onchange = function (e) { V._fig = e.target.value; V.figwall(); };
    wall.innerHTML = runs.map(function (r) {
      var f = r.figs.find(function (x) { return x[0] === ui; });
      if (!f) return "";
      var src = X.u(f[1]);
      return "<figure><a href='" + X.esc(src) + "'><img loading='lazy' src='" + X.esc(src) + "' alt='" + X.esc(r.label) + "'></a>" +
        "<figcaption><span>" + X.runLink(r) + "</span></figcaption></figure>";
    }).join("");
  };
})();

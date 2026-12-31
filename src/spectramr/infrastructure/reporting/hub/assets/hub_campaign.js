/* Campaign page views: what the campaign tests, the settings its arms change, and one figure across every arm. */
(function () {
  "use strict";
  var X = window.X, IX = window.XINDEX, V = window.XV;

  function meta() { return (IX.campaigns || {})[X.page.campaign] || {}; }
  function members() {
    var m = meta(), base = m.baselines || [];
    return X.runsShown().filter(function (r) { return r.dir; }).sort(function (a, b) {
      var ab = base.indexOf(a.id) >= 0, bb = base.indexOf(b.id) >= 0;
      return ab !== bb ? (ab ? -1 : 1) : a.label < b.label ? -1 : 1;
    });
  }

  V.purpose = function () {
    var m = meta(), runs = members();
    var names = (m.baselines || []).map(function (id) { return X.runs[id] ? X.short(X.runs[id]) : id; });
    document.getElementById("x-cp-purpose").innerHTML =
      "<p class='x-summary'>" + X.esc(m.description || "This campaign has no description in its campaign_state.json.") + "</p>" +
      "<p class='meta'>" + (names.length ? (names.length > 1 ? "Baselines: " : "Baseline: ") + X.esc(names.join(", ")) + (names.length > 1 ? ". Each arm is read against the one it shares the most settings with." : ".") :
        "No arm is marked as the baseline.") + "</p>" + armNotes(runs, m) +
      (X.mlflowExp(X.page.campaign) ? "<p class='x-links'><a href='" + X.esc(X.mlflowExp(X.page.campaign)) +
        "'>Compare these runs in MLflow</a> <span class='meta'>needs <code>mlflow ui</code> running; see the reports page</span></p>" : "");
  };

  V.design = function () {
    var m = meta(), keys = m.varied || [], ref = m.ref || {}, base = m.baselines || [];
    if (!X.absent("design", keys.length ? null : "The arms share every setting, or fewer than two have a resolved config.")) return;
    var body = members().filter(function (r) { return (m.values || {})[r.id]; }).map(function (r) {
      var vals = m.values[r.id], bv = m.values[ref[r.id]], isBase = base.indexOf(r.id) >= 0, shown = (m.shown || {})[r.id] || {};
      return "<tr" + (isBase ? " class='base'" : "") + "><td title='" + X.esc(r.name) + "'>" + X.runLink(r, X.short(r)) + (isBase ? " <span class='tag'>baseline</span>" : "") + "</td>" + keys.map(function (k) {
        var same = bv && !isBase && JSON.stringify(vals[k]) === JSON.stringify(bv[k]);
        return same ? "<td class='x-same' title='Same as the baseline'>·</td>"
          : "<td class='" + (bv && !isBase ? "x-diff" : "") + "'><div class='x-clip' title='" + X.esc(shown[k]) + "'>" + X.esc(shown[k]) + "</div></td>"; }).join("") + "</tr>";
    }).join("");
    document.getElementById("x-cp-design").innerHTML = "<table class='tbl x-design'><thead><tr><th scope='col'>Arm</th>" + keys.map(function (k) {
      return "<th scope='col' title='" + X.esc(k) + "'>" + X.esc((m.setting_labels || {})[k] || k) + "</th>"; }).join("") + "</tr></thead><tbody>" + body + "</tbody></table>" +
      (m.drift ? "<p class='meta x-foot'>" + m.drift + " more settings exist in only some of the resolved configs; they are left out.</p>" : "");
  };

  function armNotes(runs, m) {
    var items = runs.filter(function (r) { return (m.text || {})[r.id] && Object.keys(m.text[r.id]).length; }).map(function (r) {
      var t = m.text[r.id];
      return "<dt>" + X.runLink(r) + "</dt><dd>" + ["description", "hypothesis", "expected_outcome"].filter(function (k) { return t[k]; })
        .map(function (k) { return "<p><b>" + { description: "What", hypothesis: "Hypothesis", expected_outcome: "Expected" }[k] + ".</b> " + X.esc(t[k]) + "</p>"; }).join("") + "</dd>";
    });
    return items.length ? "<details class='x-notes'><summary>What each arm tests (" + items.length + ")</summary><dl>" + items.join("") + "</dl></details>" : "";
  }

  V.figwall = function () {
    var runs = members().filter(function (r) { return (r.figs || []).length; });
    var ids = Array.from(new Set([].concat.apply([], runs.map(function (r) { return r.figs.map(function (f) { return f[0]; }); })))).sort();
    var ctl = document.getElementById("x-cp-figs-ctl"), wall = document.getElementById("x-cp-figs");
    if (!X.absent("figwall", ids.length ? null : "No run in this campaign has end-of-run report figures.")) return;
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

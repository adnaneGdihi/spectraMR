/* Run page: summary, test results, diagnostics, validation images, snapshots and figures. */
(function () {
  "use strict";
  var X = window.X, IX = window.XINDEX, V = window.XV;
  var HEAD = IX.headline || [];
  // Three different null spaces are named apart: coil, unmeasured k-space, and the forward operator.
  var GROUPS = [
    ["Coil null space", "Energy of the reconstruction outside the span of the coil maps.", /^null_space_residual|coil_null|coil_manifold|nucert/],
    ["Unmeasured k-space", "Error on the k-space bins the mask did not sample.", /null_band|unacquired|acquired_bin/],
    ["Error by k-space band", "Low, mid and high bands of the bias/variance decomposition.", /^band_/],
    ["Bias and variance", "From repeated acquisitions: bias², variance, and the noise-corrected error.", /^(bias_squared|rep_variance|reference_noise_corrected_mse|nex_equivalent)$/],
    ["Data consistency", "How far the reconstruction moves away from the measured samples.", /dc_residual|kappa/],
    ["Spectral power", "Power of the reconstruction against the target, ring by ring.", /ring_power|power_ratio/],
    ["Stability", "Sensitivity of the output to its input.", /jacobian|lrjs|lipschitz|noise_gain/],
    ["Hallucination and uncertainty", "Structures not in the target, and calibration of predicted error.", /halluc|fabricat|^ece|coverage/],
  ];

  function run() { return X.runs[X.page.run]; }
  function assets() { return X.page.assets || {}; }
  function link(href, text) { return href ? "<a href='" + X.esc(X.u(href)) + "'>" + X.esc(text) + "</a>" : ""; }

  // The headline: did it finish, what did it score, and what did it cost.
  function tiles(r, a) {
    var ts = IX.tests.filter(function (t) { return t.run === r.id; }), m = X.state.metric, fin = a.final || {};
    var t = ts.find(function (x) { return x.variant === "inference"; }) || ts.sort(function (x, y) { return x.ended < y.ended ? 1 : -1; })[0];
    var v = t && m ? t.metrics[m] : null, zf = v != null ? X.zf(t.metrics, m) : null;
    X.tiles("x-run-tiles", [["Status", r.status === "success" ? "Finished" : r.status === "failed" ? "Crashed" : "No run summary", r.error_type, { success: "ok", failed: "bad" }[r.status] || ""],
      [m ? X.name(m) : "", v == null ? null : X.fmt(v), t ? "test, " + t.variant + " folder" : ""],
      ["Over zero-filled", zf == null ? null : X.signed(v - zf), "input " + X.fmt(zf)],
      ["Best checkpoint", fin.early_stopping_best_iteration != null ? "step " + Number(fin.early_stopping_best_iteration).toLocaleString() : null, fin.early_stopping_best_value != null ? "selected at " + X.fmt(fin.early_stopping_best_value) : ""],
      ["Wall time", r.duration_h != null ? r.duration_h.toFixed(1) + " h" : null, window.XGPU(r.gpu)]]);
  }

  function facts() {
    var r = run(), a = assets(), camp = (IX.campaigns || {})[r.campaign] || {}, text = (camp.text || {})[r.id] || {};
    var base = (camp.ref || {})[r.id], bv = base ? (camp.values || {})[base] || {} : {}, mine = (camp.values || {})[r.id] || {};
    var diffs = base && base !== r.id ? (camp.varied || []).filter(function (k) { return JSON.stringify(mine[k]) !== JSON.stringify(bv[k]); }) : [];
    tiles(r, a);
    var rows = [["Error", r.error], ["Campaign", null], ["Role", (camp.roles || {})[r.id]],
      ["Model", r.model], ["Strategy", r.strategy], ["Parameters", r.params ? Number(r.params).toLocaleString() : null],
      ["Acceleration", r.R != null ? "R" + r.R + (r.pattern ? ", " + r.pattern : "") : null], ["Host", r.host], ["Started", (r.started || "").replace("T", " ").slice(0, 16)],
      ["Code", r.sha]];
    var dl = rows.filter(function (x) { return x[1] != null && x[1] !== "" || x[0] === "Campaign"; }).map(function (x) {
      var v = x[0] === "Campaign" ? "<a href='" + X.esc(X.campaignHref(r.campaign) || "#") + "'>" + X.esc(r.campaign) + "</a>" : X.esc(x[1]);
      return "<div><dt>" + X.esc(x[0]) + "</dt><dd" + (x[0] === "Error" ? " class='bad'" : "") + ">" + v + "</dd></div>";
    }).join("");
    var notes = ["description", "hypothesis", "expected_outcome"].filter(function (k) { return text[k]; }).map(function (k) {
      return "<p><b>" + { description: "What", hypothesis: "Hypothesis", expected_outcome: "Expected" }[k] + ".</b> " + X.esc(text[k]) + "</p>"; }).join("");
    var baseName = base && X.runs[base] ? X.short(X.runs[base]) : "the baseline", shown = (camp.shown || {})[r.id] || {}, baseShown = (camp.shown || {})[base] || {};
    var diffHtml = diffs.length ? "<h3>What this arm changes</h3><div class='tbl-wrap'><table class='tbl x-design'><thead><tr><th scope='col'>Setting</th><th scope='col'>This run</th><th scope='col'>" +
      X.esc(baseName) + "</th></tr></thead><tbody>" + diffs.map(function (k) {
        return "<tr><td title='" + X.esc(k) + "'>" + X.esc((camp.setting_labels || {})[k] || k) + "</td><td>" + X.esc(shown[k]) + "</td><td>" + X.esc(baseShown[k]) + "</td></tr>"; }).join("") + "</tbody></table></div>" : "";
    var L = a.links || {};
    var ml = X.mlflowRun(r.id);
    var links = [link(r.dir, "Run folder"), link(L.config, "Resolved config"), link(L.summary_md, "Report summary"), link(L.qc, "QC report (written by older runs)"),
      ml ? "<a href='" + X.esc(ml) + "'>Open in MLflow</a>" : ""].filter(Boolean).join(" ");
    var tb = L.tensorboard ? "<p class='meta'>Gradient and weight histograms: <code>tensorboard --logdir " + X.esc(X.page.folder + "/tensorboard") +
      " --samples_per_plugin images=0,histograms=0</code></p>" : "";
    var tbls = (a.tables || []).map(function (t) { return link(t[1], t[0]); }).join(" ");
    document.getElementById("x-run-facts").innerHTML = notes + "<dl class='x-facts'>" + dl + "</dl>" + diffHtml +
      (links ? "<p class='x-links'>" + links + "</p>" : "") + (tbls ? "<p class='x-links meta'>Tables: " + tbls + "</p>" : "") + tb;
  }

  function tests() {
    var rows = IX.tests.filter(function (t) { return t.run === X.page.run; });
    groups();
    if (!X.absent("run-tests", rows.length ? null : "This run has no test pass. Run <code>campaign infer</code> on it and rebuild the hub.")) return;
    var have = HEAD.filter(function (m) { return rows.some(function (t) { return t.metrics[m] != null; }); });
    var cols = [{ key: "variant", label: "Inference folder", fmt: function (t) { return X.esc(t.variant) + (t.report ? " " + link(t.report, "slices") : ""); } },
      { key: "ckpt", label: "Checkpoint" }, { key: "n_cases", label: "Cases", num: true }, { key: "ended", label: "Finished", fmt: function (t) { return X.esc((t.ended || "").slice(0, 16).replace("T", " ")); } }]
      .concat(have.map(function (m) { return { key: m, label: X.label(m), num: true, dir: X.better(m) }; }));
    X.table("x-run-tests", cols, rows.map(function (t) {
      return Object.assign({ variant: t.variant, ckpt: X.ckpt(t), n_cases: t.n_cases, ended: t.ended, report: t.report }, t.metrics);
    }), { sortKey: "ended", asc: false, noBest: true });
  }

  // Per contrast / acquisition-situation summaries the test pass wrote (summary_by_group.csv).
  function groups() {
    var all = assets().test_groups || {}, node = document.getElementById("x-run-groups"), vs = Object.keys(all);
    if (!node) { node = X.el("div", { id: "x-run-groups" }); document.getElementById("x-run-tests").after(node); }
    if (!vs.length) { node.innerHTML = ""; return; }
    var st = V._grp = V._grp || { v: vs[0], m: null };
    var rows = all[st.v] || [], ms = Array.from(new Set(rows.map(function (r) { return r[1]; }))).sort();
    st.m = ms.indexOf(st.m) >= 0 ? st.m : (HEAD.filter(function (m) { return ms.indexOf(m) >= 0; })[0] || ms[0]);
    node.innerHTML = "<h3>By contrast and acquisition</h3><div class='x-ctl'><label>Folder " + X.select(vs, st.v, "id='x-grp-v'") + "</label>" +
      "<label>Metric " + X.select(X.metricOpts(ms), st.m, "id='x-grp-m'") + "</label></div><div id='x-grp-t' class='tbl-wrap'></div>";
    node.querySelector("#x-grp-v").onchange = function (e) { st.v = e.target.value; groups(); };
    node.querySelector("#x-grp-m").onchange = function (e) { st.m = e.target.value; groups(); };
    X.table("x-grp-t", [{ key: "grouping", label: "Split by" }, { key: "group", label: "Group" }, { key: "n", label: "Slices", num: true },
      { key: "mean", label: "Mean", num: true, dir: X.better(st.m) }, { key: "std", label: "SD", num: true }, { key: "median", label: "Median", num: true }],
      rows.filter(function (r) { return r[1] === st.m; }).map(function (r) { return { grouping: r[0], group: r[2], n: r[3], mean: r[4], std: r[5], median: r[6] }; }),
      { sortKey: "grouping", asc: true });
  }

  function diagnostics() {
    var rows = IX.tests.filter(function (t) { return t.run === X.page.run; }), fe = assets().final_eval || {};
    var all = rows.map(function (t) { return [t.variant, t.metrics]; });
    if (Object.keys(fe).length) all.push(["end of training (val)", fe]);
    var names = Array.from(new Set([].concat.apply([], all.map(function (c) { return Object.keys(c[1]); }))));
    var html = GROUPS.map(function (g) {
      var ms = names.filter(function (n) { return g[2].test(n); }).sort();
      if (!ms.length) return "";
      var cols = all.filter(function (c) { return ms.some(function (m) { return c[1][m] != null; }); });
      if (g[0] === "Error by k-space band") return "<h3>" + X.esc(g[0]) + "</h3><p class='meta'>" + X.esc(g[1]) + "</p>" + bandTable(ms, cols);
      return "<h3>" + X.esc(g[0]) + "</h3><p class='meta'>" + X.esc(g[1]) + "</p><div class='tbl-wrap'><table class='tbl'><thead><tr><th scope='col'>Metric</th>" +
        cols.map(function (c) { return "<th scope='col' class='num'>" + X.esc(c[0]) + "</th>"; }).join("") + "</tr></thead><tbody>" +
        ms.map(function (m) { return "<tr><td>" + X.esc(X.label(m)) + "</td>" + cols.map(function (c) { return "<td class='num'>" + X.esc(X.fmt(c[1][m])) + "</td>"; }).join("") + "</tr>"; }).join("") +
        "</tbody></table></div>";
    }).join("");
    if (X.absent("run-diag", html ? null : "This run computed none of the diagnostic metrics. They are chosen per arm in <code>validation.scoring.compute</code>.")) document.getElementById("x-run-diag").innerHTML = html;
  }

  // band_<quantity>_<low|mid|high>: one row per quantity, low/mid/high side by side per folder.
  function bandTable(ms, cols) {
    var BANDS = ["low", "mid", "high"], qs = Array.from(new Set(ms.map(function (m) { return m.replace(/^band_|_(low|mid|high)$/g, ""); })));
    var head = "<tr><th scope='col' rowspan='2'>Quantity</th>" + cols.map(function (c) { return "<th scope='colgroup' colspan='3' class='num'>" + X.esc(c[0]) + "</th>"; }).join("") + "</tr>" +
      "<tr>" + cols.map(function () { return BANDS.map(function (b) { return "<th scope='col' class='num'>" + b + "</th>"; }).join(""); }).join("") + "</tr>";
    var body = qs.map(function (q) {
      var dir = X.better("band_" + q + "_low");
      return "<tr><td>" + X.esc(X.name("band_" + q + "_low").replace(", low band", "")) + (dir ? " " + (dir === "higher" ? "↑" : "↓") : "") + "</td>" + cols.map(function (c) {
        return BANDS.map(function (b) { return "<td class='num'>" + X.esc(X.fmt(c[1]["band_" + q + "_" + b])) + "</td>"; }).join(""); }).join("") + "</tr>";
    }).join("");
    return "<div class='tbl-wrap'><table class='tbl'><thead>" + head + "</thead><tbody>" + body + "</tbody></table></div>";
  }

  function validation() {
    var steps = assets().val_images || [], node = document.getElementById("x-run-val");
    if (!X.absent("run-val", steps.length ? null : "This run saved no validation images.")) return;
    node.innerHTML = "<div class='x-ctl'><label>Validation step <input type='range' id='x-val-i' min='0' max='" + (steps.length - 1) + "' value='" + (steps.length - 1) + "'></label>" +
      "<b id='x-val-step'></b></div><div id='x-val-imgs' class='x-sl-img'></div>";
    var draw = function (i) {
      var s = steps[i];
      document.getElementById("x-val-step").textContent = "step " + s.step.toLocaleString() + " (" + (i + 1) + " of " + steps.length + ")";
      document.getElementById("x-val-imgs").innerHTML = [["Reconstruction", s.fake], ["Reference", s.real]].map(function (p) {
        return (p[1] || []).map(function (src) { src = X.u(src); return "<figure><a href='" + X.esc(src) + "'><img src='" + X.esc(src) + "' alt='" + p[0] + "'></a><figcaption>" + p[0] + "</figcaption></figure>"; }).join("");
      }).join("");
    };
    var input = document.getElementById("x-val-i");
    input.oninput = function () { draw(+input.value); };
    draw(steps.length - 1);
  }

  function snapshots() {
    var snaps = assets().snapshots || [], node = document.getElementById("x-run-snap");
    if (!X.absent("run-snap", snaps.length ? null : "This run wrote no debug snapshots.")) return;
    node.innerHTML = "<div class='x-ctl'><label>Snapshot " + X.select(snaps.map(function (s, i) { return [String(i), s.phase + ", step " + s.step]; }), "0", "id='x-snap'") + "</label></div><div id='x-snap-imgs' class='gallery'></div>";
    var draw = function (i) {
      document.getElementById("x-snap-imgs").innerHTML = snaps[i].files.map(function (f) {
        var src = X.u(f[1]); return "<figure><a href='" + X.esc(src) + "'><img loading='lazy' src='" + X.esc(src) + "' alt='" + X.esc(f[0]) + "'></a><figcaption><span>" + X.esc(f[0]) + "</span></figcaption></figure>"; }).join("");
    };
    document.getElementById("x-snap").onchange = function (e) { draw(+e.target.value); };
    draw(0);
  }

  function figures() {
    var figs = assets().figures || [], node = document.getElementById("x-run-figs"), fams = [];
    if (!X.absent("run-figs", figs.length ? null : "The end-of-run report drew no figures for this run.")) return;
    figs.forEach(function (f) { if (fams.indexOf(f.family) < 0) fams.push(f.family); });
    node.innerHTML = fams.map(function (fam, i) {
      var tiles = figs.filter(function (f) { return f.family === fam; }).map(function (f) {
        var src = X.u(f.png);
        return "<figure><a href='" + X.esc(src) + "'><img loading='lazy' src='" + X.esc(src) + "' alt='" + X.esc(f.caption) + "'></a>" +
          "<figcaption><span>" + X.esc(f.caption) + "</span><span class='fmt'>" + (f.pdf ? link(f.pdf, "PDF") : "") + "</span></figcaption></figure>"; });
      return "<details class='x-fam'" + (i === 0 ? " open" : "") + "><summary>" + X.esc(fam) + " <span class='meta'>" + tiles.length + "</span></summary><div class='gallery'>" + tiles.join("") + "</div></details>";
    }).join("");
  }

  // Layer x step heatmap from analysis/gradient_logs/gradient_norms.csv.
  function gradients() {
    var g = assets().gradients, node = document.getElementById("x-run-grads"), ctl = document.getElementById("x-run-grads-ctl");
    if (!X.absent("run-grads", g ? null : "No gradient log. Newer runs write <code>analysis/gradient_logs/gradient_norms.csv</code>.")) return;
    var which = V._gm = V._gm || "update_ratio";
    ctl.innerHTML = "<label>Show " + X.select([["update_ratio", "update / weight ratio (log10)"], ["grad_share", "share of the gradient norm"]], which, "id='x-gm'") + "</label>";
    ctl.querySelector("#x-gm").onchange = function (e) { V._gm = e.target.value; gradients(); };
    var log = which === "update_ratio";
    var z = g[which].map(function (row) { return row.map(function (v) { return v == null || (log && v <= 0) ? null : log ? Math.log10(v) : v; }); });
    X.plot("x-run-grads", [{ type: "heatmap", x: g.iterations, y: g.layers, z: z, colorscale: "Viridis",
      colorbar: { title: { text: log ? "log10 ratio" : "share" } }, hovertemplate: "%{y}<br>step %{x}<br>%{z:.3g}<extra></extra>" }],
      { height: Math.min(900, 160 + 14 * g.layers.length), margin: { l: 10, t: 20 }, yaxis: { automargin: true, autorange: "reversed", tickfont: { size: 10 } },
        xaxis: { title: { text: "step" } } });
  }

  // Term x term cosine at the latest sampled step, and cosine over steps for the worst pairs.
  function conflict() {
    var c = assets().conflict, node = document.getElementById("x-run-conflict");
    if (!X.absent("run-conflict", c ? null : "Turn on <code>logging.diagnostics.gradient_conflict</code> to record it.")) return;
    var steps = Object.keys(c);
    node.innerHTML = steps.map(function (s, i) {
      var local = c[s].world_size > 1 ? " · rank 0's batch share (rank_local, " + c[s].world_size + " ranks)" : "";
      return "<h4>" + X.esc(s) + " <span class='meta'>step " + c[s].iteration + local + "</span></h4><div id='x-cf-m" + i + "'></div><div id='x-cf-l" + i + "'></div>";
    }).join("");
    steps.forEach(function (s, i) {
      var e = c[s];
      X.plot("x-cf-m" + i, [{ type: "heatmap", x: e.terms, y: e.terms, z: e.matrix, zmin: -1, zmax: 1, colorscale: "RdBu",
        colorbar: { title: { text: "cos" } }, hovertemplate: "%{y} / %{x}<br>cos %{z:.3f}<extra></extra>" }],
        { height: 140 + 28 * e.terms.length, margin: { l: 10, t: 20 }, yaxis: { automargin: true, autorange: "reversed" }, xaxis: { automargin: true } });
      X.plot("x-cf-l" + i, e.lines.map(function (l) { return { type: "scatter", mode: "lines+markers", name: l.pair, x: l.x, y: l.cos }; }),
        { height: 300, margin: { t: 20 }, yaxis: { title: { text: "cos" }, range: [-1, 1] }, xaxis: { title: { text: "step" } } });
    });
  }

  // Saliency per phase-encode line of each probed test slice, acquired vs unacquired.
  function saliency() {
    var s = assets().saliency, node = document.getElementById("x-run-saliency");
    if (!X.absent("run-saliency", s ? null : "Turn on <code>logging.diagnostics.kspace_line_saliency</code> to record it.")) return;
    node.innerHTML = s.slices.map(function (e, i) {
      return "<h4>" + X.esc(e.case) + " <span class='meta'>slice " + e.slice + "</span></h4><div id='x-sal-" + i + "'></div>";
    }).join("");
    s.slices.forEach(function (e, i) {
      X.plot("x-sal-" + i, [[1, "acquired (drop-one)"], [0, "unacquired (add-one)"]].map(function (g) {
        var ix = e.acquired.map(function (a, j) { return a === g[0] ? j : -1; }).filter(function (j) { return j >= 0; });
        return { type: "bar", name: g[1], x: ix.map(function (j) { return e.line[j]; }), y: ix.map(function (j) { return e.saliency[j]; }),
          hovertemplate: "line %{x}<br>%{y:.3g}<extra>" + g[1] + "</extra>" };
      }), { height: 260, margin: { t: 20 }, barmode: "overlay", xaxis: { title: { text: "phase-encode line" } },
        yaxis: { title: { text: "nrmse change (positive: line helps)" } } });
    });
  }

  // 2-D PCA of the pooled bottleneck features of one pass (analysis/embeddings/*.npz).
  function embed() {
    var e = assets().embeddings, node = document.getElementById("x-run-embed"), ctl = document.getElementById("x-run-embed-ctl");
    if (!X.absent("run-embed", e ? null : "Turn on <code>logging.diagnostics.embeddings</code> to record them.")) return;
    var keys = Object.keys(e), k = V._emb = keys.indexOf(V._emb) >= 0 ? V._emb : keys[keys.length - 1], p = e[k];
    ctl.innerHTML = "<label>Pass " + X.select(keys, k, "id='x-emb'") + "</label> <span class='meta'>" + p.n + " samples, " +
      X.esc(p.module_path) + ", coloured by " + X.esc(p.colour_by) + "</span>";
    ctl.querySelector("#x-emb").onchange = function (ev) { V._emb = ev.target.value; embed(); };
    var groups = Array.from(new Set(p.labels));
    X.plot("x-run-embed", groups.map(function (g) {
      var ix = p.labels.map(function (l, i) { return l === g ? i : -1; }).filter(function (i) { return i >= 0; });
      return { type: "scatter", mode: "markers", name: g, x: ix.map(function (i) { return p.x[i]; }), y: ix.map(function (i) { return p.y[i]; }),
        text: ix.map(function (i) { return p.R && p.R[i] != null ? "R" + p.R[i] : ""; }), marker: { size: 5 },
        hovertemplate: "%{text}<extra>" + X.esc(g) + "</extra>" };
    }), { height: 420, margin: { t: 20 }, xaxis: { title: { text: "PC1 (" + (100 * p.share[0]).toFixed(1) + "%)" } },
      yaxis: { title: { text: "PC2 (" + (100 * p.share[1]).toFixed(1) + "%)" } } });
  }

  var drawn = false;
  V.run = function () {
    tests(); diagnostics();
    if (drawn) return;
    drawn = true; facts(); gradients(); conflict(); saliency(); embed(); validation(); snapshots(); figures();
  };
})();

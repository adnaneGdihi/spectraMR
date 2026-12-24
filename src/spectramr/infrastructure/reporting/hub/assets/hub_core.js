/* Hub core: shared state, filter bar, lazy data loading, tables.
   Data: window.XINDEX {runs, tests, directions, palette}; per-run files call XLOAD. */
(function () {
  "use strict";
  var IX = window.XINDEX, X = (window.X = {}), PG = (X.page = window.XPAGE || { kind: "home", root: "" });
  X.runs = {}; IX.runs.forEach(function (r) { X.runs[r.id] = r; });
  X.cache = {}; X.waiting = {};
  X.state = {
    archived: false, smoke: false, campaigns: null, variant: "inference",
    metric: pickDefault(["sense_psnr", "psnr", "ssim"]), picked: [],
  };
  // A campaign or run page shows its own runs whatever their kind; a run page shows every folder.
  if (PG.kind !== "home") { X.state.archived = true; X.state.smoke = true; }
  if (PG.kind === "run") X.state.variant = "all";

  /* Every path in the index is relative to the hub root; X.u makes it relative to this page. */
  X.u = function (p) { return p == null || /^([a-z]+:|\/|#)/i.test(p) ? p : PG.root + p; };
  X.runHref = function (r) { return r && r.dir && r.page ? X.u(r.page) : null; };
  X.campaignHref = function (c) { var m = (IX.campaigns || {})[c]; return m ? X.u(m.page) : null; };
  // MLflow 3 opens in its GenAI views unless the link asks for the model-training ones.
  var ML = "?workflowType=machine_learning";
  X.mlflowRun = function (id) {
    var m = IX.mlflow, ids = m && m.runs[id]; return ids ? m.ui + "/#/experiments/" + ids[0] + "/runs/" + ids[1] + ML : null;
  };
  X.mlflowExp = function (c) { var m = IX.mlflow, e = m && m.experiments[c]; return e ? m.ui + "/#/experiments/" + e + "/runs" + ML : null; };
  X.runLink = function (r, text) {
    var h = X.runHref(r); return h ? "<a href='" + X.esc(h) + "'>" + X.esc(text || r.label) + "</a>" : X.esc(text || r.label);
  };

  function pickDefault(cands) {
    for (var i = 0; i < cands.length; i++) if (cands[i] in IX.directions) return cands[i];
    return Object.keys(IX.directions)[0];
  }
  X.pickDefault = pickDefault;

  /* ---------- helpers ---------- */
  X.el = function (tag, attrs, html) {
    var e = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) { e.setAttribute(k, attrs[k]); });
    if (html != null) e.innerHTML = html;
    return e;
  };
  X.esc = function (s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  };
  X.fmt = function (v) {
    if (v == null || v === "") return "";
    if (typeof v !== "number") return String(v);
    var a = Math.abs(v);
    return a !== 0 && (a < 1e-3 || a >= 1e5) ? v.toExponential(3) : +v.toPrecision(5) + "";
  };
  X.tok = function (n) { return getComputedStyle(document.documentElement).getPropertyValue("--" + n).trim(); };
  X.dark = function () { return document.documentElement.getAttribute("data-theme") === "dark"; };
  X.colour = function (i) {
    var p = X.dark() ? IX.palette.dark : IX.palette.light;
    return i < p.length ? p[i] : IX.palette.overflow;
  };
  X.better = function (metric) { return IX.directions[metric] || null; };
  X.label = function (m) {
    var d = X.better(m);
    return m + (d === "higher" ? " ↑" : d === "lower" ? " ↓" : "");
  };
  X.layout = function (extra) {
    var base = {
      paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
      font: { family: getComputedStyle(document.body).fontFamily, color: X.tok("ink-2"), size: 12 },
      margin: { l: 60, r: 20, t: 30, b: 50 }, hovermode: "closest",
      legend: { orientation: "h", y: -0.2 },
      xaxis: { gridcolor: X.tok("rule"), linecolor: X.tok("rule-strong"), zerolinecolor: X.tok("rule-strong"), automargin: true },
      yaxis: { gridcolor: X.tok("rule"), linecolor: X.tok("rule-strong"), zerolinecolor: X.tok("rule-strong"), automargin: true },
    };
    Object.keys(extra || {}).forEach(function (k) {
      base[k] = typeof extra[k] === "object" && base[k] && !Array.isArray(extra[k]) ? Object.assign({}, base[k], extra[k]) : extra[k];
    });
    return base;
  };
  X.plot = function (id, traces, layout) {
    var node = document.getElementById(id);
    if (!traces.length) { Plotly.purge(node); node.innerHTML = "<p class='empty'>Nothing to plot for this selection.</p>"; return; }
    if (!node.classList.contains("js-plotly-plot")) node.innerHTML = "";
    Plotly.react(node, traces, X.layout(layout), { responsive: true, displaylogo: false });
  };
  X.select = function (opts, value, attrs) {
    return "<select " + (attrs || "") + ">" + opts.map(function (o) {
      var v = Array.isArray(o) ? o[0] : o, t = Array.isArray(o) ? o[1] : o;
      return "<option value='" + X.esc(v) + "'" + (v === value ? " selected" : "") + ">" + X.esc(t) + "</option>";
    }).join("") + "</select>";
  };

  /* ---------- lazy per-run data ---------- */
  window.XLOAD = function (kind, key, payload) {
    X.cache[key] = payload;
    (X.waiting[key] || []).forEach(function (cb) { cb(payload); });
    delete X.waiting[key];
  };
  X.load = function (key, cb) {
    if (X.cache[key]) return cb(X.cache[key]);
    if (X.waiting[key]) return X.waiting[key].push(cb);
    X.waiting[key] = [cb];
    var s = document.createElement("script");
    s.src = window.XDATA + "/" + key + ".js";
    s.onerror = function () { delete X.waiting[key]; cb(null); };
    document.head.appendChild(s);
  };

  /* ---------- filtering ---------- */
  X.campaigns = Array.from(new Set(IX.runs.map(function (r) { return r.campaign; }))).sort();
  X.campaignColour = {};
  X.visibleRun = function (r) {
    if (PG.run) return r.id === PG.run;
    if (PG.campaign) return r.campaign === PG.campaign;
    if (r.kind === "archived" && !X.state.archived) return false;
    if (r.kind === "smoke" && !X.state.smoke) return false;
    return !X.state.campaigns || X.state.campaigns.indexOf(r.campaign) >= 0;
  };
  X.runsShown = function () { return IX.runs.filter(X.visibleRun); };
  X.testsShown = function () {
    var v = X.state.variant;
    var rows = IX.tests.filter(function (t) { return X.runs[t.run] && X.visibleRun(X.runs[t.run]); });
    if (v === "all") return rows;
    if (v === "newest") {
      var top = {};
      rows.forEach(function (t) { var b = top[t.run]; if (!b || t.ended > b.ended) top[t.run] = t; });
      return Object.keys(top).map(function (k) { return top[k]; });
    }
    return rows.filter(function (t) { return t.variant === v; });
  };
  var seen = {};
  IX.runs.forEach(function (r) { var k = r.campaign + "/" + r.name; seen[k] = (seen[k] || 0) + 1; });
  IX.runs.forEach(function (r) { r.label = r.name + (seen[r.campaign + "/" + r.name] > 1 && r.started ? " (" + r.started.slice(5, 16).replace("T", " ") + ")" : ""); });
  X.testLabel = function (t) { var r = X.runs[t.run]; return r.label + (X.state.variant === t.variant ? "" : " in " + t.variant); };
  // Plotly merges equal category labels into one bar, so charts plot on unique keys and show labels.
  X.cats = function (rows) {
    var n = {}, out = rows.map(function (r) { n[r.name] = (n[r.name] || 0) + 1; return r.name; });
    return out.map(function (name, i) { return n[name] > 1 ? name + " [" + rows[i].campaign + "]" : name; });
  };
  X.togglePick = function (id, on) {
    var p = X.state.picked, i = p.indexOf(id);
    if (on && i < 0) p.push(id); if (!on && i >= 0) p.splice(i, 1);
    X.emit("picked");
  };

  X.fail = function (e, where) {
    console.error(where || "", e);
    var n = document.getElementById("x-err");
    if (n) { n.hidden = false; n.textContent += (where ? where + ": " : "") + (e && e.message ? e.message : e) + "\n"; }
  };
  window.addEventListener("error", function (ev) { X.fail(ev.error || ev.message, "page"); });

  /* ---------- event bus ---------- */
  var subs = [];
  X.on = function (fn) { subs.push(fn); };
  X.emit = function (why) {
    var shown = Array.from(new Set(X.runsShown().map(function (r) { return r.campaign; }))).sort();
    shown.forEach(function (c, i) { X.campaignColour[c] = X.colour(i); });
    subs.forEach(function (fn) { try { fn(why); } catch (e) { X.fail(e); } });
  };

  /* ---------- filter bar ---------- */
  function filterBar() {
    var bar = document.getElementById("x-filters");
    if (!bar) return;
    var variants = Array.from(new Set(IX.tests.map(function (t) { return t.variant; }))).sort();
    var camps = X.campaigns.filter(function (c) {
      var k = IX.runs.find(function (r) { return r.campaign === c; }).kind;
      return (k !== "archived" || X.state.archived) && (k !== "smoke" || X.state.smoke);
    });
    bar.innerHTML =
      "<label>Inference folder " + X.select([["newest", "newest per run (by end time)"], ["all", "all folders (one row each)"]].concat(variants), X.state.variant, "id='x-f-variant'") + "</label>" +
      (PG.campaign ? "" : "<label><input type='checkbox' id='x-f-arch'" + (X.state.archived ? " checked" : "") + "> archived campaigns</label>" +
      "<label><input type='checkbox' id='x-f-smoke'" + (X.state.smoke ? " checked" : "") + "> smoke</label>" +
      "<details class='x-camps'><summary>Campaigns (" + (X.state.campaigns ? X.state.campaigns.length : "all") + ")</summary><div>" +
      camps.map(function (c) {
        var on = !X.state.campaigns || X.state.campaigns.indexOf(c) >= 0;
        return "<label><input type='checkbox' data-camp='" + X.esc(c) + "'" + (on ? " checked" : "") + "> " + X.esc(c) + "</label>";
      }).join("") + "<button type='button' id='x-f-all'>All</button><button type='button' id='x-f-none'>None</button></div></details>") +
      "<span class='meta' id='x-f-count'></span>";
    bar.querySelector("#x-f-variant").onchange = function (e) { X.state.variant = e.target.value; X.emit("filter"); };
    if (PG.campaign) return;
    bar.querySelector("#x-f-arch").onchange = function (e) { X.state.archived = e.target.checked; X.state.campaigns = null; filterBar(); X.emit("filter"); };
    bar.querySelector("#x-f-smoke").onchange = function (e) { X.state.smoke = e.target.checked; X.state.campaigns = null; filterBar(); X.emit("filter"); };
    bar.querySelector("#x-f-all").onclick = function () { X.state.campaigns = null; filterBar(); X.emit("filter"); };
    bar.querySelector("#x-f-none").onclick = function () { X.state.campaigns = []; filterBar(); X.emit("filter"); };
    bar.querySelectorAll("[data-camp]").forEach(function (cb) {
      cb.onchange = function () {
        X.state.campaigns = Array.from(bar.querySelectorAll("[data-camp]:checked")).map(function (x) { return x.dataset.camp; });
        bar.querySelector("summary").textContent = "Campaigns (" + X.state.campaigns.length + ")";
        X.emit("filter");
      };
    });
  }
  X.on(function () {
    var c = document.getElementById("x-f-count");
    if (c) c.textContent = X.runsShown().length + " runs, " + X.testsShown().length + " test rows";
  });

  /* ---------- sortable table ---------- */
  // cols: [{key, label, num, fmt(row)->html, dir}]; rows: objects; opts.pick(row)->run id
  X.table = function (id, cols, rows, opts) {
    var node = document.getElementById(id), st = (node._sort = node._sort || { key: opts.sortKey, asc: opts.asc });
    var sorted = rows.slice().sort(function (a, b) {
      var x = a[st.key], y = b[st.key];
      if (x == null) return 1; if (y == null) return -1;
      return (x > y ? 1 : x < y ? -1 : 0) * (st.asc ? 1 : -1);
    });
    var best = {};
    cols.forEach(function (c) {
      if (!c.dir) return;
      var vals = rows.map(function (r) { return r[c.key]; }).filter(function (v) { return v != null; });
      if (vals.length) best[c.key] = c.dir === "higher" ? Math.max.apply(null, vals) : Math.min.apply(null, vals);
    });
    var head = (opts.pick ? "<th></th>" : "") + cols.map(function (c) {
      var arrow = st.key === c.key ? (st.asc ? " ▲" : " ▼") : "";
      return "<th scope='col' data-k='" + c.key + "' class='x-sort" + (c.num ? " num" : "") + "'>" + X.esc(c.label) + arrow + "</th>";
    }).join("");
    var body = sorted.slice(0, opts.max || 500).map(function (r) {
      var pick = opts.pick ? "<td><input type='checkbox' data-pick='" + X.esc(opts.pick(r)) + "'" + (X.state.picked.indexOf(opts.pick(r)) >= 0 ? " checked" : "") + " title='Overlay in training curves'></td>" : "";
      return "<tr" + (r._flag ? " class='x-flag'" : "") + ">" + pick + cols.map(function (c) {
        var v = r[c.key], cls = (c.num ? "num" : "") + (best[c.key] != null && v === best[c.key] ? " best" : "");
        return "<td class='" + cls + "'>" + (c.fmt ? c.fmt(r) : X.esc(X.fmt(v))) + "</td>";
      }).join("") + "</tr>";
    }).join("");
    node.innerHTML = rows.length
      ? "<table class='tbl'><thead><tr>" + head + "</tr></thead><tbody>" + body + "</tbody></table>"
      : "<p class='empty'>No rows for this selection.</p>";
    node.querySelectorAll(".x-sort").forEach(function (th) {
      th.onclick = function () {
        var k = th.dataset.k; st.asc = st.key === k ? !st.asc : !(cols.find(function (c) { return c.key === k; }).dir === "higher");
        st.key = k; X.table(id, cols, rows, opts);
      };
    });
    node.querySelectorAll("[data-pick]").forEach(function (cb) { cb.onchange = function () { X.togglePick(cb.dataset.pick, cb.checked); }; });
  };

  document.addEventListener("DOMContentLoaded", function () {
    filterBar();
    new MutationObserver(function () { X.emit("theme"); })
      .observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  });
})();

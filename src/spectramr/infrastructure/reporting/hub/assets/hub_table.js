/* Hub tables: number formats, columns worth showing, and the sortable table. */
(function () {
  "use strict";
  var X = window.X;

  // One number format per column: a shared power of ten when all are small, and equal decimals.
  X.scale = function (vals, digits) {
    var top = Math.max.apply(null, vals.filter(function (v) { return typeof v === "number"; }).map(Math.abs).concat([0]));
    var e = top > 0 && (top < 0.05 || top >= 1e6) ? Math.floor(Math.log10(top)) : 0, unit = Math.pow(10, e);
    var d = top > 0 ? Math.max(0, Math.min(6, (digits || 4) - 1 - Math.floor(Math.log10(top / unit)))) : 0;
    var f = function (v) { return v == null || typeof v !== "number" ? "" : (v / unit).toFixed(d); };
    return { f: f, signed: function (v) { return v == null ? "" : (v > 0 ? "+" : v < 0 ? "−" : "") + f(Math.abs(v)); },
      suffix: e ? " ×10" + String(e).replace(/[-0-9]/g, function (c) { return c === "-" ? "⁻" : "⁰¹²³⁴⁵⁶⁷⁸⁹"[+c]; }) : "" };
  };
  // Metrics that repeat an earlier one on every row (PSNR and SENSE PSNR on coil-combined data).
  X.distinct = function (ms, rows, value) {
    var seen = {};
    return ms.filter(function (m) { var k = JSON.stringify(rows.map(function (r) { var v = value(r, m); return v == null ? null : v; })); if (seen[k]) return false; return (seen[k] = true); });
  };

  // Columns holding one value for every row say it once in a note instead of on each line.
  X.lift = function (cols, rows) {
    var same = [], keep = cols.filter(function (c) {
      var vals = new Set(rows.map(function (r) { return r[c.key] == null ? "" : r[c.key]; }));
      if (vals.size > 1 || (rows.length < 2 && !vals.has(""))) return true;
      if (!vals.has("") && vals.size) same.push(c.label + " " + X.fmt(Array.from(vals)[0]));
      return false;
    });
    return { cols: keep, note: same.join(", ") };
  };

  /* ---------- sortable table ---------- */
  // cols: [{key, label, num, fmt(row)->html, dir}]; rows: objects; opts.pick(row)->run id; opts.noBest: rows are not competitors
  X.table = function (id, cols, rows, opts) {
    var node = document.getElementById(id), st = (node._sort = node._sort || { key: opts.sortKey, asc: opts.asc });
    var sorted = rows.slice().sort(function (a, b) {
      var x = a[st.key], y = b[st.key];
      if (x == null) return 1; if (y == null) return -1;
      return (x > y ? 1 : x < y ? -1 : 0) * (st.asc ? 1 : -1);
    });
    var best = {}, scale = {};
    cols.forEach(function (c) {
      if (!c.dir) return;
      scale[c.key] = X.scale(rows.map(function (r) { return r[c.key]; }));
      var vals = rows.map(function (r) { return r[c.key]; }).filter(function (v) { return v != null; });
      if (vals.length && !opts.noBest) best[c.key] = c.dir === "higher" ? Math.max.apply(null, vals) : Math.min.apply(null, vals);
    });
    var head = (opts.pick ? "<th></th>" : "") + cols.map(function (c) {
      var arrow = st.key === c.key ? (st.asc ? " ▲" : " ▼") : "";
      return "<th scope='col' data-k='" + c.key + "' title='" + X.esc(c.title || c.key) + "' class='x-sort" + (c.num ? " num" : "") + "'>" + X.esc(c.label + (scale[c.key] ? scale[c.key].suffix : "")) + arrow + "</th>";
    }).join("");
    var body = sorted.slice(0, opts.max || 500).map(function (r) {
      var pick = opts.pick ? "<td><input type='checkbox' data-pick='" + X.esc(opts.pick(r)) + "'" + (X.state.picked.indexOf(opts.pick(r)) >= 0 ? " checked" : "") + " title='Overlay in training curves'></td>" : "";
      return "<tr" + (r._flag ? " class='x-flag'" : "") + ">" + pick + cols.map(function (c) {
        var v = r[c.key], cls = (c.num ? "num" : "") + (best[c.key] != null && v === best[c.key] ? " best" : "");
        return "<td class='" + cls + "'>" + (c.fmt ? c.fmt(r) : X.esc(scale[c.key] ? scale[c.key].f(v) : X.fmt(v))) + "</td>";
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
})();

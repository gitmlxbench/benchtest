#!/usr/bin/env python3
"""Build the public leaderboard page from community result bundles.

    python3 scripts/build_leaderboard.py [results-dir] [out-file]

Reads every benchtest result bundle (schema benchtest-result/1, exported from
the dashboard's Share button) under community-results/, checks each bundle's
sha256, and writes one self-contained HTML page (default site/index.html)
with a sortable, filterable table: one row per machine × engine × model ×
harness × run mode. The GitHub Pages workflow runs this on every push that
touches community-results/.

Stdlib only, like the rest of benchtest.
"""
import glob
import hashlib
import html
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCHEMA = "benchtest-result/1"
TASK_COLS = [("humaneval", "HumanEval"), ("mmlu", "MMLU"), ("ruler64k", "RULER"),
             ("bfcl", "BFCL"), ("polyglot", "Exercism"), ("termfix", "Terminal")]


def verify(bundle):
    b = {k: v for k, v in bundle.items() if k != "sha256"}
    body = json.dumps(b, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest() == bundle.get("sha256")


def load(results_dir):
    """(bundles, problems): valid bundles and a note for each file skipped."""
    bundles, problems = [], []
    for path in sorted(glob.glob(os.path.join(results_dir, "**", "*.json"),
                                 recursive=True)):
        rel = os.path.relpath(path, results_dir)
        try:
            with open(path, encoding="utf-8") as f:
                b = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            problems.append(f"{rel}: not readable JSON ({e})")
            continue
        if not isinstance(b, dict) or b.get("schema") != SCHEMA:
            continue          # raw run files and other JSON are not bundles
        if not verify(b):
            problems.append(f"{rel}: sha256 does not match its content "
                            "(edited after export) — skipped")
            continue
        b["_source"] = os.path.dirname(rel) or "."
        bundles.append(b)
    return bundles, problems


def _med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(statistics.median(xs), 2) if xs else None


def rows_from(bundles):
    """One leaderboard row per bundle × engine × model × harness."""
    out = []
    for b in bundles:
        run, mach = b.get("run") or {}, b.get("machine") or {}
        groups = {}
        for c in b.get("cells") or []:
            key = (c.get("framework"), c.get("model"), c.get("harness"))
            groups.setdefault(key, []).append(c)
        for (fw, model, harness), cells in groups.items():
            eng = (b.get("engines") or {}).get(fw) or {}
            done = [c for c in cells if c.get("status") == "done"]
            row = {
                "machine": mach.get("chip") or "?",
                "ram_gb": mach.get("ram_gb"),
                "engine": eng.get("name") or fw,
                "engine_version": eng.get("version"),
                "model": model,
                "harness": harness,
                "mode": run.get("mode"),
                "users": run.get("users") or 1,
                "ctx": run.get("ctx_per_user"),
                "speed": _med(c.get("tgs") or c.get("tps") for c in done),
                "ttft": _med(c.get("ttft") for c in done),
                "total": _med(c.get("agg_tok_s") for c in cells),
                "tok_per_w": _med((c.get("energy") or {}).get("tok_per_w")
                                  for c in cells),
                "failed": round(100 * (len(cells) - len(done)) / len(cells)),
                "date": time.strftime("%Y-%m-%d",
                                      time.gmtime(run.get("ts") or 0)),
                "version": b.get("benchtest_version"),
                "source": b["_source"],
            }
            for tid, _label in TASK_COLS:
                graded = [c for c in cells if c.get("task_id") == tid
                          and c.get("qa_score") is not None]
                row[tid] = _med(c["qa_score"] for c in graded)
            out.append(row)
    return out


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>benchtest leaderboard — local LLMs on Apple silicon</title>
<style>
  :root { --bg:#0d1117; --panel:#161b22; --border:#30363d; --text:#e6edf3;
          --muted:#8b949e; --accent:#58a6ff; --good:#3fb950; --bad:#f85149; }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text);
         font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
  main { max-width: 1400px; margin: 0 auto; padding: 32px 20px 60px; }
  h1 { font-size: 26px; margin: 0 0 6px; }
  p.lead { color: var(--muted); max-width: 70ch; margin: 0 0 22px; }
  .filters { display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 14px; font-size: 13px; }
  .filters label { color: var(--muted); }
  select, input { background: var(--panel); color: var(--text); border: 1px solid var(--border);
                  border-radius: 6px; padding: 5px 8px; font: inherit; margin-left: 4px; }
  .wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 10px; }
  table { border-collapse: collapse; width: 100%; font-size: 13px; }
  th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); white-space: nowrap; text-align: right; }
  th { position: sticky; top: 0; background: var(--panel); color: var(--muted); font-weight: 600;
       cursor: pointer; user-select: none; }
  th:focus-visible { outline: 2px solid var(--accent); }
  th.l, td.l { text-align: left; }
  tbody tr:hover { background: rgba(88,166,255,.06); }
  td.dim { color: var(--muted); }
  .pill { font-size: 11px; color: var(--muted); border: 1px solid var(--border); border-radius: 10px; padding: 0 6px; margin-left: 6px; }
  footer { color: var(--muted); font-size: 12.5px; margin-top: 18px; max-width: 80ch; }
  footer a { color: var(--accent); }
  .warn { color: var(--bad); font-size: 12.5px; }
</style></head>
<body><main>
<h1>Local LLMs on Apple silicon</h1>
<p class="lead">Community results from <a href="https://github.com/gitmlxbench/benchtest" style="color:var(--accent)">benchtest</a>:
real engines, real agent harnesses, official benchmarks with deterministic graders.
Speed is per user; scores are the percentage of each benchmark passed. Click a column to sort.</p>
<div class="filters">
  <label>Machine <select id="fMachine"></select></label>
  <label>Engine <select id="fEngine"></select></label>
  <label>Harness <select id="fHarness"></select></label>
  <label>Users <select id="fUsers"></select></label>
  <label>Search <input id="fText" placeholder="model name"></label>
</div>
<div class="wrap"><table>
<thead><tr>__HEAD__</tr></thead><tbody id="rows"></tbody></table></div>
__PROBLEMS__
<footer>__COUNT__ Built __BUILT__ from <code>community-results/</code>.
Each bundle carries a sha256 of its content, checked at build time.
How every score is graded, and the tests that prove it: <a href="https://github.com/gitmlxbench/benchtest/blob/main/METHODOLOGY.md">METHODOLOGY.md</a>.
To add your Mac, run benchtest, click <b>Share</b> on a run and open a pull request with the file.</footer>
</main>
<script>
const ROWS = __DATA__;
const COLS = __COLS__;
let sortKey = 'speed', sortDir = -1;
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const fmt = (v, k) => v == null ? '—' : (k === 'ttft' ? v.toFixed(2)
  : typeof v === 'number' ? (Number.isInteger(v) || v >= 100 ? v.toFixed(0) : v.toFixed(1)) : esc(v));
function fill(id, vals) {
  const el = document.getElementById(id);
  el.innerHTML = '<option value="">All</option>' + [...new Set(vals)].filter(v => v !== '' && v != null)
    .sort((a, b) => (typeof a === 'number' ? a - b : String(a).localeCompare(String(b))))
    .map(v => `<option>${esc(v)}</option>`).join('');
  el.onchange = render;
}
function render() {
  const f = id => document.getElementById(id).value;
  const q = f('fText').toLowerCase();
  const rows = ROWS.filter(r => (!f('fMachine') || r.machine === f('fMachine'))
    && (!f('fEngine') || r.engine === f('fEngine')) && (!f('fHarness') || r.harness === f('fHarness'))
    && (!f('fUsers') || String(r.users) === f('fUsers')) && (!q || String(r.model).toLowerCase().includes(q)));
  rows.sort((a, b) => {
    const x = a[sortKey], y = b[sortKey];
    if (x == null) return 1; if (y == null) return -1;
    return (typeof x === 'number' ? x - y : String(x).localeCompare(String(y))) * sortDir;
  });
  document.getElementById('rows').innerHTML = rows.map(r => '<tr>' + COLS.map(([k, , cls]) => {
    let v = fmt(r[k], k);
    if (k === 'machine' && r.ram_gb) v += ` <span class="pill">${r.ram_gb} GB</span>`;
    if (k === 'engine' && r.engine_version) v = `<span title="${esc(r.engine_version)}">${v}</span>`;
    if (k === 'ctx' && r.ctx) v = Math.round(r.ctx / 1024) + 'K';
    return `<td class="${cls || ''}">${v}</td>`;
  }).join('') + '</tr>').join('') || `<tr><td class="l dim" colspan="${COLS.length}">No results match these filters.</td></tr>`;
}
document.querySelectorAll('th').forEach(th => {
  const go = () => { const k = th.dataset.k; sortDir = sortKey === k ? -sortDir : -1; sortKey = k; render(); };
  th.onclick = go; th.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } };
});
fill('fMachine', ROWS.map(r => r.machine)); fill('fEngine', ROWS.map(r => r.engine));
fill('fHarness', ROWS.map(r => r.harness)); fill('fUsers', ROWS.map(r => r.users));
document.getElementById('fHarness').value = ROWS.some(r => r.harness === 'Raw (api)') ? 'Raw (api)' : '';
document.getElementById('fText').oninput = render;
render();
</script></body></html>
"""

COLS = [("machine", "Machine", "l"), ("engine", "Engine", "l"), ("model", "Model", "l"),
        ("harness", "Harness", "l"), ("users", "Users", ""), ("ctx", "Context", ""),
        ("speed", "Speed/user tok/s", ""), ("ttft", "TTFT s", ""), ("total", "Total tok/s", "")] + \
       [(tid, label + " %", "") for tid, label in TASK_COLS] + \
       [("tok_per_w", "tok/s per W", ""), ("failed", "Failed %", ""), ("date", "Date", "l")]


def build(results_dir, out_file):
    bundles, problems = load(results_dir)
    rows = rows_from(bundles)
    head = "".join(f'<th class="{cls}" data-k="{k}" tabindex="0">{html.escape(label)}</th>'
                   for k, label, cls in COLS)
    probs = ("<p class=\"warn\">Skipped: " + "; ".join(html.escape(p) for p in problems)
             + "</p>") if problems else ""
    page = (PAGE.replace("__HEAD__", head)
            .replace("__DATA__", json.dumps(rows).replace("</", "<\\/"))
            .replace("__COLS__", json.dumps(COLS))
            .replace("__PROBLEMS__", probs)
            .replace("__COUNT__", f"{len(bundles)} result bundle(s), {len(rows)} rows.")
            .replace("__BUILT__", time.strftime("%Y-%m-%d", time.gmtime())))
    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(page)
    return len(bundles), len(rows), problems


def main(argv):
    results_dir = argv[1] if len(argv) > 1 else os.path.join(ROOT, "community-results")
    out_file = argv[2] if len(argv) > 2 else os.path.join(ROOT, "site", "index.html")
    n, r, problems = build(results_dir, out_file)
    for p in problems:
        print("skipped:", p, file=sys.stderr)
    print(f"leaderboard: {n} bundle(s), {r} row(s) -> {out_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

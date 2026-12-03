"""Phase 1 lock action 1-2: build results/phase1/GATE_REPORT.md from the metric files; exit 1 unless all PASS."""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
M = ROOT / "results/phase1/metrics"
ITEMS = [("1.1 Single neurons vs authors' code", "neuron_check.json", "S1 Fig, S1 Table"),
         ("1.2 Network healthy vs PD", "network_check.json", "Fig 2A-B"),
         ("1.3 DBS effect and recording model", "dbs_check.json", "Fig 2C-D"),
         ("1.4 dt halving and Brian2", "numerics_check.json", "S2 Fig"),
         ("1.5a Mean-field beta", "meanfield_check.json", "Fig 2E"),
         ("1.5b GPU throughput", "throughput.json", "S3 Fig, Methods"),
         ("Forward checks F1-F3", "forward_checks.json", "(Phases 2, 5, 7)")]
lines = ["# Phase 1 Gate Report", "",
         "Simulator: `src/dbsrl/simulator`, version in every output's provenance. Decisions and disclosures: "
         "`results/CHANGE_LOG.md` (Phase 1 entries).", "",
         "| Step | Result | Gates | Evidence | Paper |", "|---|---|---|---|---|"]
ok_all = True
for name, fn, paper in ITEMS:
    d = json.loads((M / fn).read_text())
    ok = bool(d["PASS"]); ok_all &= ok
    gates = d.get("gates") or {k: v for k, v in d.items() if isinstance(v, dict) and "PASS" in v}
    gs = ", ".join(f"{k}: {'PASS' if v['PASS'] else 'FAIL'}" for k, v in gates.items()) if gates else "T1: " + ("PASS" if ok else "FAIL")
    lines.append(f"| {name} | **{'PASS' if ok else 'FAIL'}** | {gs} | `metrics/{fn}` | {paper} |")
lines += ["", f"**Phase 1 overall: {'PASS' if ok_all else 'FAIL'}**", ""]
(ROOT / "results/phase1/GATE_REPORT.md").write_text("\n".join(lines))
print("\n".join(lines))
sys.exit(0 if ok_all else 1)

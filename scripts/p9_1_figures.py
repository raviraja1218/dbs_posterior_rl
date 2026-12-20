"""Step 9.1: build the paper figures from locked files only. usage: python scripts/p9_1_figures.py [Fig3 Fig4 ...]
Each module verifies the locked phases it reads; every file read is logged with its SHA-256.
Outputs: paper/figures/*.{tif,pdf} (+ preview PNG), results/phase9/logs/figures_log.json and figures_log.txt."""
import importlib
import os

os.environ.setdefault("SOURCE_DATE_EPOCH", "1798761600")  # fixed PDF/PNG dates (2027-01-01): reproducible bytes (9.4)
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.plotting import style  # noqa: E402
from dbsrl.plotting.common import Ctx, export  # noqa: E402

FIGS = {"Fig1": ("fig1", False), "Fig2": ("fig2", False), "Fig3": ("fig3", False), "Fig4": ("fig4", False), "Fig5": ("fig5", False), "Fig6": ("fig6", False),
        "S1_Fig": ("figS1", True), "S2_Fig": ("figS2", True), "S3_Fig": ("figS3", True), "S4_Fig": ("figS4", True),
        "S5_Fig": ("figS5", True), "S6_Fig": ("figS6", True), "S7_Fig": ("figS7", True), "S8_Fig": ("figS8", True)}
DEV = "--dev" in sys.argv
want = [a for a in sys.argv[1:] if not a.startswith("--")] or list(FIGS)
head = pv.git_hash(require_clean=not DEV)
style.apply()
LOG = pv.ROOT / "results/phase9/logs"; LOG.mkdir(parents=True, exist_ok=True)
logf = LOG / "figures_log.json"
log = json.loads(logf.read_text()) if logf.exists() else {}
for name in want:
    mod_name, supp = FIGS[name]
    mod = importlib.import_module(f"dbsrl.plotting.{mod_name}")
    t0 = time.time()
    ctx = Ctx(mod.PHASES)
    fig = mod.make(ctx)
    info = export(fig, name, supp=supp)
    info.update({"module": f"src/dbsrl/plotting/{mod_name}.py", "phases_verified": list(mod.PHASES), "sources": ctx.sources, "unlisted_data_files": ctx.unlisted,
                 "git": head, "font": style.font_name(), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    log[name] = info
    print(f"{name}: {info['width_in']} x {info['height_in']} in, {len(ctx.sources)} locked sources, font {info['font']}, "
          f"{time.time() - t0:.1f} s" + (f"; {len(ctx.unlisted)} data files from pre-checksum phases" if ctx.unlisted else ""))
logf.write_text(json.dumps(log, indent=1))
(LOG / "figures_log.txt").write_text("\n".join(
    f"{k}: {v['width_in']} x {v['height_in']} in, {v['dpi']} dpi, {v['module']}\n" + "\n".join(f"   {s}  {p}" + ("  (unlisted: phase predates data checksums)" if p in v.get("unlisted_data_files", []) else "") for p, s in v["sources"].items())
    for k, v in sorted(log.items())) + "\n")
print(f"figures built: {len(want)}; log: results/phase9/logs/figures_log.txt")

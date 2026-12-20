"""One command rebuilds every paper figure and table from the locked results and checks them against the committed
versions (step 9.4). usage: python scripts/p9_reproduce.py
Needs: the dbsrl environment (environment.yml) and data/ linked to the simulation data (README, "Data").
Comparison: CSV/LaTeX tables and PDF figures byte for byte; TIFF/PNG figures by pixel array (image metadata may differ).
The committed files and logs are restored after each build, so a run leaves the working tree as it was.
Writes results/phase9/logs/reproduce_check.txt; exit code 0 only with 0 differences."""
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image

R = pathlib.Path(__file__).resolve().parents[1]
sh = lambda *a: subprocess.run(a, cwd=R, check=True, capture_output=True, text=True).stdout
TMP = pathlib.Path(tempfile.mkdtemp(prefix="p9_repro_"))
t0 = time.time()


def build(script, folder):
    r = subprocess.run([sys.executable, "-W", "ignore", f"scripts/{script}"], cwd=R, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"{script} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    shutil.copytree(R / folder, TMP / folder, dirs_exist_ok=True)       # keep the rebuilt outputs
    subprocess.run(["git", "checkout", "--", folder, "results/phase9/logs"], cwd=R, check=True)   # restore committed


if sh("git", "status", "--porcelain").strip():
    sys.exit("working tree not clean: commit or stash first")
build("p9_1_figures.py", "paper/figures")
build("p9_3_tables.py", "paper/tables")
tracked = [f for f in sh("git", "ls-files", "paper/figures", "paper/tables").splitlines()]
same, diff, missing = [], [], []
for f in tracked:
    a, b = R / f, TMP / f
    if not b.exists():
        missing.append(f); continue
    if f.endswith((".tif", ".png")):
        eq = np.array_equal(np.asarray(Image.open(a)), np.asarray(Image.open(b)))
    else:
        eq = a.read_bytes() == b.read_bytes()
    (same if eq else diff).append(f)
L = [f"p9_reproduce at commit {sh('git', 'rev-parse', 'HEAD').strip()[:12]} in {R}",
     f"rebuilt and compared: {len(tracked)} files (figures: {sum(f.startswith('paper/figures') for f in tracked)}, "
     f"tables: {sum(f.startswith('paper/tables') for f in tracked)})",
     f"identical: {len(same)}; different: {len(diff)}; not rebuilt: {len(missing)}",
     *[f"   DIFFERENT {f}" for f in diff], *[f"   NOT REBUILT {f}" for f in missing],
     f"time: {(time.time() - t0) / 60:.1f} min", "REPRODUCE PASS" if not diff and not missing else "REPRODUCE FAIL"]
(R / "results/phase9/logs/reproduce_check.txt").write_text("\n".join(L) + "\n")
shutil.rmtree(TMP, ignore_errors=True)
print("\n".join(L))
sys.exit(0 if not diff and not missing else 1)

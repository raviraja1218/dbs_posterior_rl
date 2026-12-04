"""Step 2.5: Phase 2 data audit (provenance, seeds, sizes, checksums). Sealed test truths are NOT opened:
their integrity is checked by SHA-256 against results/phase2/logs/sealing.txt and by file mode (0400).

Checks (Execution Plan 2.5):
  A1 every live Phase 2 data file (data/p2_pilot_100, data/p2_cohort, data/p2_sim_bank) carries provenance
     (simulator version + Git hash, seed, config, parameters, time). A file without it is not data: it is
     deleted and listed. The zarr bank is one data object: group attrs provenance + one record per stage
  A2 sealed files: checksum unchanged and mode 0400
  A3 no duplicate network seeds within Phase 2 (pilot, population, cohort, bank) and none shared with the
     Phase 1 seed list; device-noise seeds and JAX key seeds unique within their role
  A4 size report and free-disk check (df /mnt/c and the data partition)
Outputs: results/phase2/logs/provenance_audit.txt, results/phase2/data_checksums.sha256
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import zarr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402

DEV = "--dev" in sys.argv
pv.verify_locked(0); pv.verify_locked(1)
pv.git_hash(require_clean=not DEV)
R = pv.ROOT
LIVE = ["data/p2_pilot_100", "data/p2_cohort", "data/p2_sim_bank"]
SEALED = ["data/p2_cohort/test_SEALED/truth_SEALED.json", "data/p2_cohort/test_SEALED/clean_SEALED.npz"]
out, ok = [], {}
say = lambda s="": (out.append(s), print(s))

# ---------------- A1 provenance
say("A1 provenance of every live Phase 2 data file")
deleted, a1 = [], True
for folder in LIVE:
    for dp, dn, fn in os.walk(R / folder):
        dn[:] = [d for d in dn if not d.endswith(".zarr")]
        for name in sorted(fn):
            p = pathlib.Path(dp) / name; rel = str(p.relative_to(R))
            if rel in SEALED:
                say(f"  SEALED (not opened; see A2)  {rel}"); continue
            meta = None
            try:
                if name.endswith(".npz"):
                    with np.load(p, allow_pickle=False) as d:
                        meta = json.loads(str(d["meta"])) if "meta" in d.files else None
                elif name.endswith(".json"):
                    j = json.loads(p.read_text()); meta = j.get("provenance", j)
            except Exception as e:          # unreadable = not data
                meta = None; say(f"  unreadable {rel}: {e}")
            if meta is not None and pv.has_provenance(meta):
                say(f"  ok  {rel}  (seed {meta['seed']}, {meta['simulator_version']})")
            else:
                if not DEV:
                    p.unlink()
                deleted.append(rel); say(f"  NO PROVENANCE -> deleted (not data)  {rel}")
    for z in sorted((R / folder).glob("*.zarr")):
        g = zarr.open_group(str(z), mode="r")
        sp = dict(g.attrs.get("stage_provenance", {}))
        good = pv.has_provenance(dict(g.attrs.get("provenance", {}))) and set(sp) == {"1", "2", "3"} \
            and all(pv.has_provenance(v) for v in sp.values())
        done, stage = g["done"][:], g["stage"][:]
        good = good and bool(done.all()) and bool(np.isin(stage, [1, 2, 3]).all())
        a1 &= good
        say(f"  {'ok' if good else 'FAIL'}  {z.relative_to(R)}  (group provenance + stages {sorted(sp)}; "
            f"{int(done.sum())}/{len(done)} items done)")
ok["A1_provenance"] = a1
say(f"  files deleted for missing provenance: {len(deleted)}")

# ---------------- A2 sealing
say("A2 sealed test files")
seal = {}
for line in (R / "results/phase2/logs/sealing.txt").read_text().splitlines():
    parts = line.split()
    if len(parts) == 2 and len(parts[0]) == 64:
        seal[parts[1]] = parts[0]
a2 = True
for rel in SEALED:
    p = R / rel
    same = p.exists() and pv.sha256(p) == seal.get(rel)
    mode = oct(p.stat().st_mode & 0o777) if p.exists() else "missing"
    a2 &= bool(same and mode == "0o400")
    say(f"  {'ok' if same else 'CHANGED'}  mode {mode}  {rel}")
ok["A2_sealed_unchanged"] = a2

# ---------------- A3 seeds
say("A3 seeds")
pil = np.load(R / "data/p2_pilot_100/pilot.npz")
src = lambda f: (R / "scripts" / f).read_text()
import re
pop0 = int(re.search(r"np\.arange\((\d+), \d+\)\s*$", src("p2_2_population_sim.py").split("POP_DRAW_SEED, POP_SEEDS =")[1].splitlines()[0]).group(1))
pop_seeds = np.arange(pop0, pop0 + 50)
cv = json.loads((R / "results/phase2/metrics/cohort_validity.json").read_text())
cm = cv["provenance"]
dev = np.load(R / "data/p2_cohort/dev/cohort_dev.npz")
rej = json.loads((R / "results/phase2/logs/p2_3_rejections.json").read_text())["rejections"]
n_pat = int(cm["n_patients"])
cohort_seeds = np.arange(cm["network_seed_base"], cm["network_seed_base"] + n_pat)
if rej:   # redraws replace the slot seed; reconstruct from the log (no sealed file is opened)
    cohort_seeds = np.unique(np.concatenate([cohort_seeds, [r["network_seed"] for r in rej],
                                             np.arange(cm["redraw_seed_base"], cm["redraw_seed_base"] + len(rej))]))
assert set(dev["network_seed"].tolist()) <= set(cohort_seeds.tolist())
g = zarr.open_group(str(R / "data/p2_sim_bank/bank_v1.zarr"), mode="r")
bank_net, bank_dev = g["network_seed"][:], g["device_seed"][:]
rec = np.load(R / "data/p2_cohort/test_SEALED/recordings/recordings_test.npz")
dev_seeds_cohort = np.concatenate([dev["device_seed_off"], dev["device_seed_on"], rec["device_seed_off"], rec["device_seed_on"]])
nets = {"pilot": pil["network_seeds"], "population (OFF+ON share)": pop_seeds, "cohort (OFF+ON share)": cohort_seeds,
        "bank": bank_net}
alln = np.concatenate(list(nets.values()))
dup_net = int(len(alln) - len(np.unique(alln)))
P1 = set(range(100, 110)) | set(range(200, 215)) | set(range(300, 305)) | set(range(400, 405)) | \
     set(range(500, 520)) | set(range(600, 620)) | set(range(700, 705)) | set(range(800, 900)) | \
     set(range(900, 905)) | set(range(910, 915))
p1_overlap = int(len(set(alln.tolist()) & P1))
alld = np.concatenate([dev_seeds_cohort, bank_dev])
dup_dev = int(len(alld) - len(np.unique(alld)))
pm = json.loads((R / "data/p2_pilot_100/pilot.json").read_text())
bm = dict(g.attrs["provenance"])
pop_key = int(re.search(r"POP_DRAW_SEED, POP_SEEDS = (\d+)", src("p2_2_pilot.py")).group(1))
jax_keys = [int(pm["seed"]), pop_key] + \
           [int(cm["sim_key_base"]) + int(k[5:]) for k in cm["backend"]] + \
           [int(bm["key_seed_base"]) + s for k, (a, b) in bm["stages"].items() for s in range(a, b, int(bm["batch"]))]
dup_key = len(jax_keys) - len(set(jax_keys))
p1_keys = len(set(jax_keys) & {0, 1, 2, 13, 15})
for k, v in nets.items():
    say(f"  network seeds {k:26s} {int(v.min())}-{int(v.max())}  (n {len(np.unique(v))})")
say(f"  device-noise seeds: cohort {int(dev_seeds_cohort.min())}-{int(dev_seeds_cohort.max())}, bank {int(bank_dev.min())}-{int(bank_dev.max())}")
say(f"  JAX key seeds: {len(jax_keys)} (pilot, population, cohort rounds, bank batches)")
say(f"  duplicates: network {dup_net}, device {dup_dev}, JAX keys {dup_key}; overlap with Phase 1: network {p1_overlap}, JAX keys {p1_keys}")
say("  note: numpy parameter-draw seeds (21, 34-43) and JAX keys 34/35 are below 20,000; they do not overlap any "
    "Phase 1 seed and use separate generators from the network seeds")
ok["A3_seeds_unique"] = dup_net == 0 and dup_dev == 0 and dup_key == 0 and p1_overlap == 0 and p1_keys == 0

# ---------------- A4 sizes, free disk, checksums
say("A4 sizes and disk")
def du(p):
    return sum(f.stat().st_size for f in pathlib.Path(p).rglob("*") if f.is_file()) / 1e9
for folder in LIVE + ["data/superseded_prior_v1"]:
    if (R / folder).exists():
        say(f"  {folder:32s} {du(R / folder):8.3f} GB")
say(f"  data partition free {shutil.disk_usage(str(R / 'data')).free / 1e9:.1f} GB")
dfc = subprocess.run(["df", "-h", "/mnt/c"], capture_output=True, text=True).stdout.strip()
say("  df -h /mnt/c:\n    " + dfc.replace("\n", "\n    "))
ok["A4_storage_within_40GB"] = du(R / "data/p2_sim_bank") <= 40
lines = []
for folder in LIVE:
    for f in sorted((R / folder).rglob("*")):
        if f.is_file():
            lines.append(f"{pv.sha256(f)}  {f.relative_to(R)}")
(R / "results/phase2").mkdir(parents=True, exist_ok=True)
(R / "results/phase2/data_checksums.sha256").write_text("\n".join(lines) + "\n")
say(f"  data checksums: {len(lines)} files -> results/phase2/data_checksums.sha256")

say()
for k, v in ok.items():
    say(f"{k:26s} {'PASS' if v else 'FAIL'}")
PASS = all(ok.values())
say("STEP 2.5 PASS" if PASS else "STEP 2.5 FAIL")
(R / "results/phase2/logs").mkdir(parents=True, exist_ok=True)
(R / "results/phase2/logs/provenance_audit.txt").write_text("\n".join(out) + "\n")
pv.write_json(R / "results/phase2/metrics/audit.json", {"checks": ok, "PASS": PASS, "deleted_no_provenance": deleted})

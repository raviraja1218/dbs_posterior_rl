"""Step 8.1 (+ inventory for 8.2): streamed download of the ds004998 resting-state MedOff/MedOn recordings.

Definitions (CHANGE_LOG, written before the run; claude/phase8_execution_plan.md):
  list     OpenNeuro GraphQL, latest snapshot, files(recursive: true) {filename urls size id}. Selected: MEG .fif files
           (including split parts) whose name contains "task-Rest" and a MedOff or MedOn label, plus the BIDS sidecars
           (dataset_description.json, participants.tsv/json, and the *_channels.tsv, *_meg.json, *_scans.tsv of the
           selected recordings). The full list and the selected subset with sizes are printed and saved first.
  disk     before each recording: free space (min of the WSL disk and Windows C:, which holds the WSL virtual disk
           and does not shrink) - recording size must stay >= 10 GB; otherwise stop (phase may be SKIPPED).
  stream   per recording (all split parts): download -> SHA-256 + size recorded -> read with MNE (all parts) -> keep only
           channels whose name contains "LFP" -> save float32 data, sampling rate, channel names, annotations and
           measurement info to <dataset folder>/lfp/<recording>.npz -> delete the .fif parts (Rule: data kept small;
           checksums recorded first). Sidecars are kept. No zip is downloaded; any archive found is deleted.
  resume   recordings whose .npz exists are skipped; partial downloads are restarted.
Outputs: data/p8_openneuro_ds004998/{lfp/*.npz, sidecars}, results/phase8/logs/download_log.txt (+ file_list.tsv),
results/phase8/tables/dataset_inventory.csv."""
import csv
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys
import time

import numpy as np
import requests

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402

R = pv.ROOT
DS = R / "data/p8_openneuro_ds004998"; LFP = DS / "lfp"; LOGS = R / "results/phase8/logs"; TAB = R / "results/phase8/tables"
for d in (DS, LFP, LOGS, TAB):
    d.mkdir(parents=True, exist_ok=True)
MIN_FREE = 10 * 1024 ** 3
LOG = None


def free_bytes():
    """Free space that matters: the WSL disk and the Windows C: drive that holds its virtual disk (it does not shrink)."""
    fr = [shutil.disk_usage(DS).free]
    if os.path.isdir("/mnt/c"):
        fr.append(shutil.disk_usage("/mnt/c").free)
    return min(fr)


def log(msg):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
    print(line, flush=True); LOG.write(line + "\n"); LOG.flush()


for ph in range(8):
    pv.verify_locked(ph)
pv.git_hash(require_clean=True)
LOG = open(LOGS / "download_log.txt", "a")
q = '{ dataset(id: "ds004998") { latestSnapshot { tag files(recursive: true) { filename urls size id } } } }'
r = requests.post("https://openneuro.org/crn/graphql", json={"query": q}, timeout=120); r.raise_for_status()
snap = r.json()["data"]["dataset"]["latestSnapshot"]; files = snap["files"]
log(f"ds004998 snapshot {snap['tag']}: {len(files)} files, {sum(f['size'] or 0 for f in files) / 1e9:.1f} GB in total")
with open(LOGS / "file_list.tsv", "w") as fh:
    fh.write("filename\tsize\n"); fh.writelines(f"{f['filename']}\t{f['size']}\n" for f in files)
med = lambda n: re.search(r"Med(Off|On)", n)
fif = [f for f in files if f["filename"].endswith(".fif") and "task-Rest" in f["filename"] and med(f["filename"])]
key = lambda n: re.sub(r"_split-\d+", "", n)                       # recording = file name without the split label
recs = {}
for f in fif:
    recs.setdefault(key(f["filename"]), []).append(f)
stems = {re.sub(r"_meg(\.fif)?$", "", re.sub(r"_split-\d+", "", k.rsplit("/", 1)[-1].replace(".fif", ""))) for k in recs}
side = [f for f in files if f["filename"].rsplit("/", 1)[-1] in ("dataset_description.json", "participants.tsv", "participants.json",
        "README", "CHANGES") or (f["filename"].endswith(("_channels.tsv", "_meg.json", "_scans.tsv"))
        and any(s in f["filename"] for s in stems)) or f["filename"].endswith("_scans.tsv")]
tot = sum(f["size"] or 0 for f in fif)
labels = sorted({m.group(0) for f in fif for m in [med(f["filename"])]})
subs = sorted({f["filename"].split("/")[0] for f in fif})
log(f"selected: {len(recs)} resting-state recordings ({len(fif)} .fif parts, {tot / 1e9:.1f} GB) from {len(subs)} subjects; "
    f"medication labels {labels}; {len(side)} sidecar files")
biggest = max(sum(p["size"] for p in v) for v in recs.values()) if recs else 0
free = free_bytes()
log(f"disk free {free / 1e9:.1f} GB; largest recording {biggest / 1e9:.2f} GB; streaming keeps >= 10 GB free: "
    f"{'yes' if free - biggest >= MIN_FREE else 'NO'}")
if not recs:
    sys.exit("no resting-state MedOff/MedOn recordings matched: see results/phase8/logs/file_list.tsv")
if free - biggest < MIN_FREE:
    sys.exit("not enough disk for streaming with 10 GB kept free: Phase 8 to be marked SKIPPED")


def fetch(f, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    for att in range(1, 4):
        try:
            with requests.get(f["urls"][0], stream=True, timeout=120) as resp:
                resp.raise_for_status(); h = hashlib.sha256(); tmp = out.with_suffix(out.suffix + ".part")
                with open(tmp, "wb") as fo:
                    for chunk in resp.iter_content(1 << 22):
                        fo.write(chunk); h.update(chunk)
            if f["size"] and tmp.stat().st_size != f["size"]:
                raise IOError(f"size {tmp.stat().st_size} != {f['size']}")
            tmp.rename(out); return h.hexdigest()
        except Exception as e:                                       # noqa: BLE001
            log(f"  download attempt {att} failed for {f['filename']}: {e!r}")
    raise SystemExit(f"download failed 3 times: {f['filename']} (resumable: rerun)")


for f in side:
    out = DS / f["filename"]
    if not out.exists():
        log(f"sidecar {f['filename']} sha256 {fetch(f, out)}")
import mne  # noqa: E402
mne.set_log_level("ERROR")
inv_f = TAB / "dataset_inventory.csv"
inv = list(csv.DictReader(open(inv_f))) if inv_f.exists() else []
done = {r["recording"] for r in inv}
for i, (rk, parts) in enumerate(sorted(recs.items())):
    name = rk.rsplit("/", 1)[-1].replace(".fif", "")
    if name in done and (LFP / f"{name}.npz").exists():
        continue
    size = sum(p["size"] for p in parts)
    if free_bytes() - size < MIN_FREE:
        sys.exit(f"stop before {name}: free space would fall below 10 GB (resumable after freeing space)")
    hashes = {}
    for p in sorted(parts, key=lambda p: p["filename"]):
        hashes[p["filename"]] = fetch(p, DS / p["filename"])
    first = DS / sorted(parts, key=lambda p: p["filename"])[0]["filename"]
    raw = mne.io.read_raw_fif(first, preload=False, allow_maxshield=True)
    ch = [c for c in raw.ch_names if "LFP" in c.upper()]
    if ch:
        data = raw.get_data(picks=ch).astype(np.float32)
        ann = [{"onset": float(a["onset"]), "duration": float(a["duration"]), "description": a["description"]} for a in raw.annotations]
        np.savez_compressed(LFP / f"{name}.npz", data=data, sfreq=raw.info["sfreq"], ch_names=np.array(ch),
                            annotations=json.dumps(ann), meas_date=str(raw.info["meas_date"]), source_sha256=json.dumps(hashes))
    m = re.search(r"(sub-[^_/]+)", name); s = re.search(r"(ses-[^_/]+)", name); md = med(name)
    row = {"recording": name, "subject": m.group(1) if m else "", "session": s.group(1) if s else "",
           "medication": md.group(0) if md else "", "parts": len(parts), "bytes": size, "sfreq": raw.info["sfreq"],
           "n_lfp": len(ch), "lfp_channels": ";".join(ch), "duration_s": round(raw.n_times / raw.info["sfreq"], 1),
           "sha256": ";".join(hashes.values())}
    raw.close()
    for p in parts:
        (DS / p["filename"]).unlink()
    inv.append(row)
    with open(inv_f, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row)); w.writeheader(); w.writerows(inv)
    log(f"[{len(inv)}/{len(recs)}] {name}: {len(ch)} LFP channels, {row['duration_s']} s at {row['sfreq']:.0f} Hz; "
        f".fif deleted; free {free_bytes() / 1e9:.1f} GB")
for z in list(DS.rglob("*.zip")) + list(DS.rglob("*.tar*")):
    z.unlink(); log(f"archive deleted: {z.name}")
subj = sorted({r["subject"] for r in inv})
log(f"DONE: {len(inv)} recordings from {len(subj)} subjects; MedOff {sum(r['medication'] == 'MedOff' for r in inv)}, "
    f"MedOn {sum(r['medication'] == 'MedOn' for r in inv)}; recordings without LFP {sum(int(r['n_lfp']) == 0 for r in inv)}; "
    f"free {free_bytes() / 1e9:.1f} GB")
print("STEP 8.1 PASS (all selected recordings downloaded, checksummed, LFP extracted; no archives left)"
      if len(inv) == len(recs) else "STEP 8.1 FAIL")

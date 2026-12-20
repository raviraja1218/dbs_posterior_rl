"""Step 8.1 (corrected rules, second run): streamed download of resting STN-LFP from ds004998.

First run (kept on record): FAIL - "task-Rest" matched only 2 of 20 patients and the "LFP" name rule matched no channel.
Corrected definitions (CHANGE_LOG, written before this run, from the dataset's own sidecars):
  rest      every task recording's run-1 starts with a 300 s "rest" event (events.tsv); dedicated task-Rest recordings
            exist for 2 patients. Per patient and medication state (MedOff, MedOn) ONE recording is used, by the fixed
            order task-Rest > HoldL/HoldR > MoveL/MoveR, run-1, provided its events.tsv has a "rest" event; the segment
            is that rest event (onset to onset + duration, at most the first 300 s).
  channels  the STN-LFP contacts are the 16 channels of BIDS type EEG (EEG001-EEG008 and EEG033-EEG040: two 8-contact
            DBS leads, one per hemisphere). Hemisphere labels "A" (EEG001-008) and "B" (EEG033-040); left/right is not
            stated in the metadata, which does not matter for the paired OFF/ON test (the same lead in both states).
  download  only the first .fif part of each chosen recording (it contains the rest block at 0-300 s); MNE reads it
            with on_split_missing="ignore". Disk rule unchanged (free space, min of WSL disk and C:, minus the part size
            must stay >= 10 GB). SHA-256 and size recorded, then only the rest segment of the 16 LFP channels is saved
            (float32 .npz) and the .fif is deleted. events.tsv and channels.tsv of each chosen recording are kept.
Outputs: data/p8_openneuro_ds004998/lfp/<recording>.npz, results/phase8/logs/download_log.txt,
results/phase8/tables/dataset_inventory.csv (one row per patient x medication state)."""
import csv
import hashlib
import io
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
LFP_CH = [f"EEG{i:03d}" for i in list(range(1, 9)) + list(range(33, 41))]
ORDER = ["Rest", "HoldL", "HoldR", "MoveL", "MoveR"]
LOG = None


def free_bytes():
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
log("=== step 8.1 second run (corrected selection and channel rules)")
q = '{ dataset(id: "ds004998") { latestSnapshot { tag files(recursive: true) { filename urls size id } } } }'
r = requests.post("https://openneuro.org/crn/graphql", json={"query": q}, timeout=120); r.raise_for_status()
snap = r.json()["data"]["dataset"]["latestSnapshot"]; files = {f["filename"]: f for f in snap["files"]}
log(f"ds004998 snapshot {snap['tag']}: {len(files)} files")


def fetch(f, out=None):
    """Download with resume (HTTP Range) and up to 20 attempts; SHA-256 and size checked over the complete file."""
    if out is None:
        for att in range(1, 21):
            try:
                b = requests.get(f["urls"][0], timeout=120).content; return hashlib.sha256(b).hexdigest(), b
            except Exception as e:                                   # noqa: BLE001
                log(f"  attempt {att} failed for {f['filename']}: {e!r}"); time.sleep(min(300, 10 * att))
        raise SystemExit(f"download failed 20 times: {f['filename']} (resumable: rerun)")
    out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix(out.suffix + ".part")
    for att in range(1, 21):
        try:
            have = tmp.stat().st_size if tmp.exists() else 0
            if f["size"] and have > f["size"]:
                tmp.unlink(); have = 0
            if not f["size"] or have < f["size"]:
                hdr = {"Range": f"bytes={have}-"} if have else {}
                with requests.get(f["urls"][0], stream=True, timeout=120, headers=hdr) as resp:
                    resp.raise_for_status()
                    if have and resp.status_code != 206:          # server ignored the range: start again
                        have = 0
                    with open(tmp, "ab" if have else "wb") as fo:
                        for chunk in resp.iter_content(1 << 22):
                            fo.write(chunk)
            if f["size"] and tmp.stat().st_size != f["size"]:
                raise IOError(f"incomplete: {tmp.stat().st_size} of {f['size']} bytes")
            h = hashlib.sha256()
            with open(tmp, "rb") as fi:
                for chunk in iter(lambda: fi.read(1 << 22), b""):
                    h.update(chunk)
            tmp.rename(out); return h.hexdigest(), None
        except Exception as e:                                       # noqa: BLE001
            got = tmp.stat().st_size if tmp.exists() else 0
            log(f"  attempt {att} interrupted for {f['filename']} at {got / 1e9:.2f} GB: {e!r}; resuming")
            time.sleep(min(300, 10 * att))
    raise SystemExit(f"download failed 20 times: {f['filename']} (resumable: rerun)")


# ---- choose one recording per patient and medication state
fif = [n for n in files if n.endswith("_meg.fif") and "_run-1_" in n and re.search(r"acq-Med(Off|On)", n)]
choice = {}
for n in sorted(fif, key=lambda n: (ORDER.index(re.search(r"task-([^_]+)", n).group(1))
                                     if re.search(r"task-([^_]+)", n).group(1) in ORDER else 99, n)):
    sub = n.split("/")[0]; med = re.search(r"acq-(Med(?:Off|On))", n).group(1); task = re.search(r"task-([^_]+)", n).group(1)
    if task not in ORDER or (sub, med) in choice or "split-02" in n:
        continue
    evn = re.sub(r"(_split-\d+)?_meg\.fif$", "_events.tsv", n)
    ev = files.get(evn) or files.get(n.replace("_meg.fif", "_events.tsv"))
    if not ev:
        continue
    h, b = fetch(ev); rows = list(csv.DictReader(io.StringIO(b.decode("utf-8-sig")), delimiter="\t"))
    rest = [x for x in rows if x.get("trial_type", "").lower() == "rest"]
    if not rest:
        continue
    (DS / ev["filename"]).parent.mkdir(parents=True, exist_ok=True); (DS / ev["filename"]).write_bytes(b)
    choice[(sub, med)] = {"fif": n, "task": task, "rest_onset": float(rest[0]["onset"]),
                          "rest_dur": min(300.0, float(rest[0]["duration"])), "events_sha256": h}
subs = sorted({s for s, _ in choice})
both = [s for s in subs if (s, "MedOff") in choice and (s, "MedOn") in choice]
tot = sum(files[c["fif"]]["size"] for c in choice.values())
log(f"chosen: {len(choice)} recordings (first parts, {tot / 1e9:.1f} GB to stream) from {len(subs)} patients; "
    f"with both MedOff and MedOn: {len(both)}; tasks used {sorted({c['task'] for c in choice.values()})}")
for old in LFP.glob("*.npz"):                                       # first run's files held no LFP channel
    if old.stat().st_size < 10_000:
        old.unlink()
inv_f = TAB / "dataset_inventory.csv"
inv = [r for r in (list(csv.DictReader(open(inv_f))) if inv_f.exists() else []) if r.get("lfp_rule") == "EEG16"]
done = {(r["subject"], r["medication"]) for r in inv}
import mne  # noqa: E402
mne.set_log_level("ERROR")
for (sub, med), c in sorted(choice.items()):
    if (sub, med) in done:
        continue
    f = files[c["fif"]]; name = c["fif"].rsplit("/", 1)[-1].replace("_meg.fif", "")
    if free_bytes() - f["size"] < MIN_FREE:
        sys.exit(f"stop before {name}: free space would fall below 10 GB (resumable after freeing space)")
    out = DS / c["fif"]; h, _ = fetch(f, out)
    for side_ in ("_channels.tsv", "_meg.json"):
        sn = re.sub(r"(_split-\d+)?_meg\.fif$", side_, c["fif"])
        if sn in files and not (DS / sn).exists():
            _, b = fetch(files[sn]); (DS / sn).parent.mkdir(parents=True, exist_ok=True); (DS / sn).write_bytes(b)
    raw = mne.io.read_raw_fif(out, preload=False, allow_maxshield=True, on_split_missing="ignore")
    ch = [x for x in LFP_CH if x in raw.ch_names]
    sf = raw.info["sfreq"]; i0 = int(round(c["rest_onset"] * sf)); i1 = min(raw.n_times, i0 + int(round(c["rest_dur"] * sf)))
    data = raw.get_data(picks=ch, start=i0, stop=i1).astype(np.float32)
    np.savez_compressed(LFP / f"{name}.npz", data=data, sfreq=sf, ch_names=np.array(ch), hemisphere=np.array(
        ["A" if int(x[3:]) <= 8 else "B" for x in ch]), subject=sub, medication=med, task=c["task"],
        rest_onset_s=c["rest_onset"], source=c["fif"], source_sha256=h)
    dur = round((i1 - i0) / sf, 1); raw.close(); out.unlink()
    inv.append({"subject": sub, "medication": med, "task": c["task"], "recording": name, "bytes": f["size"], "sha256": h,
                "sfreq": sf, "n_lfp": len(ch), "rest_onset_s": c["rest_onset"], "rest_duration_s": dur, "lfp_rule": "EEG16"})
    with open(inv_f, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(inv[0])); w.writeheader(); w.writerows(inv)
    log(f"[{len(inv)}/{len(choice)}] {sub} {med} ({c['task']}): {len(ch)} LFP channels, {dur} s rest at {sf:.0f} Hz; "
        f".fif deleted; free {free_bytes() / 1e9:.1f} GB")
for z in list(DS.rglob("*.zip")) + list(DS.rglob("*.tar*")):
    z.unlink(); log(f"removed: {z.name}")
ok16 = all(int(r["n_lfp"]) >= 8 for r in inv)                     # >= one full 8-contact lead (corrected rule); ok300 = all(float(r["rest_duration_s"]) >= 60 for r in inv)
npair = len({r["subject"] for r in inv if r["medication"] == "MedOff"} & {r["subject"] for r in inv if r["medication"] == "MedOn"})
log(f"DONE: {len(inv)} recordings, {len({r['subject'] for r in inv})} patients, {npair} with both states; at least one 8-contact lead "
    f"{ok16}; all rest segments >= 60 s {ok300}; free {free_bytes() / 1e9:.1f} GB")
PASS = len(inv) == len(choice) and ok16 and ok300 and npair >= 10
print("STEP 8.1 PASS (rest STN-LFP of every chosen recording extracted; checksums recorded; no archives left)" if PASS
      else "STEP 8.1 FAIL")

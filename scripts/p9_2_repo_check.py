"""Step 9.2 pre-push check (definitions: CHANGE_LOG 2026-12-20 step 9.2). Writes results/phase9/logs/repo_check.txt.
R1 no tracked file >= 100 MB (GitHub hard limit); the 20 largest tracked files and the total are listed.
R2 nothing under data/ is tracked (OpenNeuro recordings, raw simulations and the sealed truth stay local).
R3 secret scan over every text blob in the whole history (all refs) and the working tree: tokens, private keys, passwords,
   tracked .env files. Must be empty.
R4 tags phase0-locked ... phase8-locked exist.
Exit code 0 only if all pass."""
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sh = lambda *a: subprocess.run(a, cwd=ROOT, capture_output=True, text=True, check=True).stdout
PAT = {"github_token": r"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}",
       "aws_key": r"AKIA[0-9A-Z]{16}", "private_key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
       "slack_token": r"xox[abprs]-[A-Za-z0-9-]{10,}", "openai_anthropic_key": r"sk-(?:ant-)?[A-Za-z0-9_-]{24,}",
       "hf_token": r"hf_[A-Za-z0-9]{30,}", "google_api_key": r"AIza[0-9A-Za-z_-]{35}",
       "password_assignment": r"(?i)(password|passwd|secret|api_key|apikey|access_token)\s*[:=]\s*['\"][^'\"\s]{6,}['\"]"}
B = r"(?<![A-Za-z0-9_-])"                                   # token must start a word: "task-HoldR..." is not "sk-..."
RX = {k: re.compile(v if k == "password_assignment" or v.startswith("-----") else B + "(?:" + v + ")") for k, v in PAT.items()}
out, ok = [], {}

files = [l for l in sh("git", "ls-files", "-z").split("\0") if l]
sizes = sorted(((ROOT / f).stat().st_size if (ROOT / f).is_file() else 0, f) for f in files)[::-1]
big = [(s, f) for s, f in sizes if s >= 100 * 2**20]
ok["R1"] = not big
out += [f"R1 tracked files: {len(files)}, total {sum(s for s, _ in sizes) / 2**20:.1f} MB; files >= 100 MB: {len(big)}",
        *[f"   {s / 2**20:9.1f} MB  {f}" for s, f in sizes[:20]]]
data = [f for f in files if f == "data" or f.startswith("data/")]
ok["R2"] = not data
out += [f"R2 tracked under data/: {len(data)}", *[f"   {f}" for f in data[:20]]]

hits = []
blobs = {}
for line in sh("git", "rev-list", "--all", "--objects").splitlines():
    sha, _, path = line.partition(" ")
    if path:
        blobs.setdefault(sha, path)
p = subprocess.Popen(["git", "cat-file", "--batch"], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
for sha, path in blobs.items():
    p.stdin.write((sha + "\n").encode()); p.stdin.flush()
    head = p.stdout.readline().split()
    if len(head) < 3:
        continue
    n = int(head[2]); body = p.stdout.read(n); p.stdout.read(1)
    if head[1] != b"blob" or n > 5 * 2**20 or b"\0" in body[:8000]:
        continue
    txt = body.decode("utf-8", "replace")
    for k, rx in RX.items():
        for m in rx.finditer(txt):
            hits.append((k, path, sha[:10], m.group(0)[:12] + "…"))
p.stdin.close(); p.wait()
envs = [f for f in set(blobs.values()) | set(files) if pathlib.PurePosixPath(f).name in (".env", ".env.local", "credentials.json", ".netrc")]
ok["R3"] = not hits and not envs
out += [f"R3 secret scan: {len(blobs)} objects in history scanned; hits {len(hits)}; .env/credential files {len(envs)}",
        *[f"   {n} x {k}: {path}" for (k, path), n in __import__("collections").Counter((k, pa) for k, pa, _, _ in hits).most_common()],
        *[f"   {k}: {path} (blob {s}) starts '{v}'" for k, path, s, v in hits[:10]], *[f"   file: {f}" for f in envs]]

dirty = [l for l in sh("git", "status", "--porcelain").splitlines() if l.strip()]
ok["R5"] = not dirty
out += [f"R5 working tree clean: {not dirty}" + ("" if not dirty else f" ({len(dirty)} changes)"), *[f"   {l}" for l in dirty[:20]]]
home = re.compile(r"/home/[A-Za-z0-9_.-]+|/Users/[A-Za-z0-9_.-]+|[A-Za-z]:\\Users\\[A-Za-z0-9_.-]+")
paths = {}
for f in files:
    q = ROOT / f
    if q.is_file() and q.stat().st_size < 5 * 2**20:
        b = q.read_bytes()
        if b"\0" not in b[:8000]:
            for m in home.findall(b.decode("utf-8", "replace")):
                paths.setdefault(m, set()).add(f)
out += [f"R6 (report only) personal directory paths in tracked text files: {len(paths)} distinct",
        *[f"   {k}: {len(v)} files, e.g. {sorted(v)[0]}" for k, v in sorted(paths.items())[:10]]]
tags = set(sh("git", "tag").split())
need = [f"phase{i}-locked" for i in range(9)]
ok["R4"] = all(t in tags for t in need)
out += [f"R4 lock tags present: {sum(t in tags for t in need)}/9" + ("" if ok["R4"] else f"; missing {[t for t in need if t not in tags]}")]
co = dict(l.split(": ", 1) for l in sh("git", "count-objects", "-vH").splitlines() if ": " in l)
out += [f"git store: size-pack {co.get('size-pack', '?')}, loose {co.get('size', '?')} (upload is about the pack size)"]
out += [f"{'PASS' if v else 'FAIL'} {k}" for k, v in ok.items()]
res = all(ok.values()); out.append("STEP 9.2 PRE-PUSH CHECK " + ("PASS" if res else "FAIL"))
L = ROOT / "results/phase9/logs"; L.mkdir(parents=True, exist_ok=True)
(L / "repo_check.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
sys.exit(0 if res else 1)

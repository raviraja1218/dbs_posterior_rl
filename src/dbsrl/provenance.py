"""Provenance and lock-guard utilities.

Execution Plan rules implemented here:
  * every script first checks the checksums of the locked phases it reads (stop on mismatch);
  * every data file carries simulator version + Git hash, config, seed, parameters, creation time;
  * data for the paper is never written from uncommitted code (require_clean=True).
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import platform
import subprocess
import time
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[2]


class LockError(RuntimeError):
    """Raised when a locked input does not match its recorded checksum."""


def sha256(path: str | pathlib.Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def verify_locked(phase: int) -> int:
    """Check every file listed in results/phase<phase>/checksums.sha256. Returns number checked."""
    listing = ROOT / f"results/phase{phase}/checksums.sha256"
    if not listing.exists():
        raise LockError(f"phase {phase} is not locked: {listing} missing")
    n = 0
    for line in listing.read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(maxsplit=1)
        target = ROOT / rel.lstrip("*")
        if not target.exists():
            raise LockError(f"locked file missing: {rel}")
        if sha256(target) != digest:
            raise LockError(f"checksum mismatch in locked file: {rel}")
        n += 1
    return n


_GIT_STATE: dict = {}


def git_hash(require_clean: bool = True) -> str:
    """HEAD commit, read ONCE per process (call it at script start, before any output is written);
    with require_clean, refuse if tracked files had uncommitted changes at that moment."""
    if "head" not in _GIT_STATE:
        _GIT_STATE["head"], _GIT_STATE["dirty"] = _read_git()
    head, dirty = _GIT_STATE["head"], _GIT_STATE["dirty"]
    if dirty:
        if require_clean:
            raise RuntimeError("uncommitted changes in tracked files; commit before writing data:\n" + dirty)
        return head + "-dirty"
    return head


def _read_git():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.strip()
    return head, dirty


def simulator_version(require_clean: bool = True) -> str:
    from dbsrl.simulator import __version__
    return f"{__version__}+{git_hash(require_clean)[:12]}"


def provenance_record(config_path: str | pathlib.Path, seed: int, params: dict[str, Any],
                      extra: dict[str, Any] | None = None, require_clean: bool = True) -> dict[str, Any]:
    """Metadata block that must accompany every simulation output file."""
    cfg = pathlib.Path(config_path)
    cfg_abs = cfg if cfg.is_absolute() else ROOT / cfg
    rec = {
        "simulator_version": simulator_version(require_clean),
        "git_hash": git_hash(require_clean),
        "config_path": str(cfg),
        "config_sha256": sha256(cfg_abs),
        "seed": int(seed),
        "params": {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in params.items()},
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": platform.python_version(),
    }
    try:
        import jax
        rec["jax"] = jax.__version__
    except ImportError:
        pass
    if extra:
        rec.update(extra)
    return rec


REQUIRED_KEYS = ("simulator_version", "git_hash", "config_path", "seed", "params", "created_utc")


def has_provenance(meta: dict[str, Any]) -> bool:
    """A file without these keys is not data (Execution Plan) and must be deleted."""
    return all(k in meta for k in REQUIRED_KEYS)


def write_json(path: str | pathlib.Path, obj: Any) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=False))

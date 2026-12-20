"""Shared helpers: locked-file access with a source log, and PLOS export (TIFF LZW + PDF + small PNG preview)."""
import csv
import json
import pathlib

import numpy as np

from dbsrl import provenance as pv

ROOT = pv.ROOT


class Ctx:
    """Reads only locked files; records every file read with its SHA-256 (figures_log)."""

    def __init__(self, phases):
        for ph in phases:
            pv.verify_locked(ph)
        self.phases, self.sources = list(phases), {}

    def path(self, rel):
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(rel)
        if rel not in self.sources:
            self.sources[rel] = pv.sha256(p)
        return p

    def data(self, rel, phase):
        """A file under data/: must be listed, with the same SHA-256, in results/phase<phase>/data_checksums.sha256."""
        p = self.path(rel)
        lst = ROOT / f"results/phase{phase}/data_checksums.sha256"
        want = {l.split(maxsplit=1)[1].lstrip("*").strip(): l.split()[0] for l in lst.read_text().splitlines() if l.strip()}
        if want.get(rel) != self.sources[rel]:
            raise RuntimeError(f"{rel}: not in phase {phase} data checksums or changed since the lock")
        return np.load(p, allow_pickle=False)

    def csv(self, rel):
        return list(csv.DictReader(open(self.path(rel))))

    def json(self, rel):
        return json.loads(self.path(rel).read_text())

    def npz(self, rel):
        return np.load(self.path(rel), allow_pickle=False)


def export(fig, name, supp=False, dpi=600):
    from .style import W2, HMAX
    w, h = fig.get_size_inches()
    assert w <= W2 + 1e-6 and h <= HMAX + 1e-6, f"{name}: {w:.2f} x {h:.2f} in exceeds PLOS limits"
    out = ROOT / "paper/figures" / ("supp" if supp else "")
    (out / "preview").mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.tif", dpi=dpi, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(out / "preview" / f"{name}.png", dpi=150)
    return {"name": name, "width_in": round(float(w), 3), "height_in": round(float(h), 3), "dpi": dpi,
            "files": [str((out / f"{name}.{e}").relative_to(ROOT)) for e in ("pdf", "tif")]}

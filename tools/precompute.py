"""Precompute every example's result with the app's default settings, so it shows instantly when opened, and sort
the examples best-first by the gain from fraction guidance (rmIoU with G3 minus rmIoU unguided).

    .venv/bin/python tools/precompute.py [--only REGEX]

Writes <examples folder>/precomputed/<uid>.npz (label maps + a JSON record) and adds 'gain', 'rmiou_plain',
'rmiou_guided' to each manifest entry. Defaults: SAM encoder + classical, pixels, random forest 200 trees / depth 10,
no smoothing, G3 graph cut + pull with the true fractions (+-0 pp, i.e. a 1 pp band).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np   # noqa: E402

from fracseg import examples as ex, pipeline, runner   # noqa: E402
from fracseg.settings import Settings                  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--redo", action="store_true", help="recompute examples that already have a result")
    a = ap.parse_args()
    s = Settings(use_true_fractions=True)
    cat = ex.catalogue()
    for uid, e in cat.items():
        if a.only and not re.search(a.only, uid):
            continue
        if not a.redo and (Path(e["root"]) / "precomputed" / f"{uid}.npz").exists():
            continue
        t0 = time.perf_counter()
        it = runner.example_item(uid)
        r = pipeline.run([it], s, lambda items, m: runner.get_deep(items, m, s.upsampling))
        rec = r["per_image"][0]
        maps = rec.pop("maps")
        out = Path(e["root"]) / "precomputed" / f"{uid}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        record = dict(classes=r["classes"], smap={str(k): v for k, v in r["smap"].items()},
                      per_image=_jsonable(rec), settings=json.loads(s.to_json()))
        np.savez_compressed(out, record=json.dumps(record), **{f"map_{k}": v.astype(np.uint8) for k, v in maps.items()})
        sc = rec["scores"]
        print(f"{uid}: plain {sc['plain']['rmiou']:.3f}  G3 {sc['G3']['rmiou']:.3f}  "
              f"gain {sc['G3']['rmiou'] - sc['plain']['rmiou']:+.3f}  ({time.perf_counter() - t0:.0f} s)", flush=True)
        _update_manifest(Path(e["root"]), uid, sc)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def _update_manifest(root: Path, uid: str, sc: dict):
    f = root / "manifest.json"
    m = json.loads(f.read_text())
    for e in m["images"]:
        if e["uid"] == uid:
            e["rmiou_plain"] = round(sc["plain"]["rmiou"], 4)
            e["rmiou_guided"] = round(sc["G3"]["rmiou"], 4)
            e["gain"] = round(sc["G3"]["rmiou"] - sc["plain"]["rmiou"], 4)
    m["images"].sort(key=lambda e: -e.get("gain", -9))
    f.write_text(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()

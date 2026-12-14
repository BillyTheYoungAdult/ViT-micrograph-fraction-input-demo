"""Test 2 of the spec: every option runs once, on a small crop of one example (CPU).

Each option of each pipeline step is tried once, with the other steps at their defaults (one factor at a time),
plus the Transfer path (two images, one without scribbles) and the export. Deep models are run on the CPU, so the
first use of each downloads it (SAM ~360 MB, RADIO ~400 MB, Vulture checkpoints + DINOv2-S ~100 MB).

    .venv/bin/python tests/smoke_test.py [--uid UHCS_tune__A_micrograph1112] [--skip-deep]
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np   # noqa: E402

from fracseg import export, features as fx, pipeline, runner   # noqa: E402
from fracseg.settings import Settings          # noqa: E402


def crop(it, h=200, w=260):
    """A small window that contains scribbles of every phase (the one with the most scribbled pixels)."""
    H, W = it.scrib.shape
    best, by, bx = (-1, -1), 0, 0
    for y in range(0, H - h + 1, 20):
        for x in range(0, W - w + 1, 20):
            win = it.scrib[y:y + h, x:x + w]
            v = (len(set(np.unique(win).tolist()) - {0}), int((win > 0).sum()))
            if v > best:
                best, by, bx = v, y, x
    it.img, it.scrib, it.truth = it.img[by:by + h, bx:bx + w], it.scrib[by:by + h, bx:bx + w], it.truth[by:by + h, bx:bx + w]
    it.uid = None          # a crop is not the shipped example: features are computed fresh
    return it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uid", default="UHCS_tune__A_micrograph1112")
    ap.add_argument("--skip-deep", action="store_true")
    ap.add_argument("--only", nargs="*", help="run only the option cases with these names (e.g. model=sam sam_kmeans)")
    a = ap.parse_args()
    cases = []
    for m in ([] if a.skip_deep else ["sam", "radio", "vulture_alibi", "vulture_featup"]) + ["classical"]:
        cases.append((f"model={m}", dict(model=m, upsampling="vulture" if m.startswith("vulture") else "bilinear")))
    if not a.skip_deep:
        cases.append(("vulture_alibi bilinear", dict(model="vulture_alibi", upsampling="bilinear")))
    base = dict(model="classical") if a.skip_deep else {}
    cases += [("slic", dict(base, superpixels="slic", slic_region_px=10)),
              ("sam_kmeans", dict(base, superpixels="sam_kmeans", kmeans_k=100)) if not a.skip_deep else None,
              ("gaussian", dict(base, smoothing="gaussian", gauss_sigma=2)),
              ("majority", dict(base, smoothing="majority", majority_radius=2)),
              ("densecrf", dict(base, smoothing="densecrf")),
              ("slic+densecrf", dict(base, superpixels="slic", smoothing="densecrf")),
              ("G1", dict(base, guidance="G1")), ("G2", dict(base, guidance="G2")),
              ("all three", dict(base, compare="all")), ("no guidance", dict(base, guidance="off")),
              ("typed fractions + balance", dict(base, use_true_fractions=False, fractions=[30, None, None, None, None, None],
                                                 balance=[False, True, False, False, False, False],
                                                 uncertainty=[5, 0, 0, 0, 0, 0])),
              ("depth unlimited, 50 trees", dict(base, rf_trees=50, rf_depth=0))]
    ok = 0
    cases = [c for c in cases if c and (not a.only or c[0] in a.only)]
    for name, kw in cases:
        kw = dict(dict(use_true_fractions=True), **kw)
        s = Settings(**kw)
        it = crop(runner.example_item(a.uid))
        t0 = time.perf_counter()
        try:
            r = pipeline.run([it], s, lambda items, m: runner.get_deep(items, m, s.upsampling if m == s.model else "bilinear"))
            sc = r["per_image"][0]["scores"]
            print(f"OK   {name:28s} {time.perf_counter() - t0:6.1f} s  " +
                  "  ".join(f"{k} {v['rmiou']:.3f}" for k, v in sc.items()), flush=True)
            ok += 1
        except Exception:
            print(f"FAIL {name}"); traceback.print_exc()
        fx.unload()            # one model in memory at a time (small machines)
    if a.only:
        print(f"\n{ok}/{len(cases)} option cases passed"); return
    # transfer: two crops, the second without scribbles
    s = Settings(model="classical", use_true_fractions=True)
    a1, a2 = crop(runner.example_item(a.uid)), crop(runner.example_item(a.uid), 200, 300)
    a2.img, a2.truth = a2.img[:, 40:], a2.truth[:, 40:]          # a different window: no scribbles
    a2.scrib = None
    r = pipeline.run([a1, a2], s, lambda items, m: runner.get_deep(items, m, s.upsampling))
    print("OK   transfer (2nd image unscribbled): rmIoU", [round(p["scores"]["G3"]["rmiou"], 3) for p in r["per_image"]])
    z = export.build_zip([a1, a2], r, s.to_json(), "a,b\n1,2\n",
                         ["Prediction overlays", "Ground-truth overlays", "Error maps (every phase)",
                          "Label masks (indexed PNG)", "Side-by-side figure", "Metrics CSV", "Settings JSON"], [0, 1])
    print(f"OK   export zip {len(z) / 1e3:.0f} kB")
    print(f"\n{ok}/{len(cases)} option cases passed")


if __name__ == "__main__":
    main()

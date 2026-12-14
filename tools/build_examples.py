"""Build the bundled example set from the fraction-benchmark data on Joe's PC (run once; not needed by the app).

    ~/Projects/ViT_Pipeline/.venv/bin/python tools/build_examples.py [--out examples] [--private-out examples_private]

For each of the benchmark's 41 images it writes, under examples/ (public licences) or examples_private/
(datasets whose licence forbids sharing modified copies, i.e. MetalDAM; these go to a private Hugging Face dataset):

  images/<uid>.png       the exact pixels the benchmark segmented (colour stays colour)
  scribbles/<uid>.png    Joe's scribbles (MetalDAM: simulated from the ground truth, as in the benchmark),
                         renumbered so that phase n means the same phase in every image of a set
                         (scribble value = position of its ground-truth phase in the set's phase list + 1)
  truth/<uid>.png        ground truth (class ids, 255 = not scored), with the benchmark's override applied
  tokens/<model>/<uid>.npz   SAM and RADIO token grids projected with the benchmark's dataset-wide PCA (32 numbers
                         per token), so examples never need a GPU for those two models
  pca/<model>/<dataset>.npz  that PCA, to project freshly computed tokens of the same dataset the same way
  thumbs/<uid>.jpg       gallery thumbnail
  manifest.json          one entry per image (see fracseg/examples.py)

It re-uses the benchmark's own loaders (fb_common, features_fb), so the examples are the benchmark's images.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

BENCH = Path.home() / "Projects/ViT_Pipeline/experiments/2026-12-12_fraction_benchmark"
os.environ["FB_CACHE"] = tempfile.mkdtemp(prefix="fb_cache_")      # dataset PCA is re-fitted here, then copied
sys.path.insert(0, str(BENCH))
import fb_common as fc          # noqa: E402
import features_fb as ff        # noqa: E402

PRIVATE = {"MetalDAM_val"}       # CC BY-NC-ND 4.0: no modified copies may be shared publicly
LICENCE = {
    "MetalDAM_val": "MetalDAM (ArcelorMittal & DaSCI, github.com/ari-dasci/OD-MetalDAM), CC BY-NC-ND 4.0",
    "UHCS_tune": "UHCS (Hecht et al. 2017), via the WUT-AI4Mat segmentation collection, Zenodo 24402746, CC BY 4.0",
    "DoITPoMS": "DoITPoMS Micrograph Library, University of Cambridge, CC BY-NC-SA 4.0",
    "Super": "Ni superalloy 'Super' set (Stuckner et al. 2022, NASA), via WUT-AI4Mat, Zenodo 24402746, CC BY 4.0",
    "Ni-WC": "Ni-WC metal-matrix composite SEM dataset, Zenodo 17315241, CC BY 4.0",
}
DATASET_NAME = {"MetalDAM_val": "MetalDAM", "UHCS_tune": "UHCS", "DoITPoMS": "DoITPoMS", "Super": "Super (Ni superalloy)",
                "Ni-WC": "Ni-WC composite"}
UHCS_NAMES = {"particles": ["matrix", "spheroidite particle"],
              "constituents": ["denuded zone", "cementite network", "Widmanstatten", "spheroidite matrix"],
              "dark network": ["background", "dark network"], "lamellae": ["ferrite", "lamellar cementite"]}
TOKEN_MODELS = {"sam": "sam_vit_b", "radio": "radio_v3_b"}


def save_png(a: np.ndarray, f: Path):
    f.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(f, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "examples"))
    ap.add_argument("--private-out", default=str(Path(__file__).resolve().parents[1] / "examples_private"))
    a = ap.parse_args()
    outs = {False: Path(a.out), True: Path(a.private_out)}
    its = fc.items()
    scribs = fc.load_scribbles()
    by_ds: dict[str, list] = {}
    for it in its:
        by_ds.setdefault(fc.slug(it), []).append(it)
    manifests = {False: [], True: []}
    for it in its:
        ds, u = fc.slug(it), fc.uid(it)
        priv = ds in PRIVATE
        out = outs[priv]
        img = fc.model_input(it)
        truth = it["truth"].astype(np.uint8)
        s = scribs[u]
        smap = fc.scribble_map(s, truth)
        use = list(it["use"])
        names = UHCS_NAMES[it["group"]] if ds == "UHCS_tune" else list(it["classes"])
        # renumber: scribble value = 1 + position of its GT class in `use` (dropped if it only covers ignored px)
        new = np.zeros_like(s)
        for c, g in smap.items():
            if g >= 0 and g in use:
                new[s == c] = use.index(g) + 1
        # truth renumbered the same way: GT class use[j] -> j (so phase n <-> truth n - 1). Classes that exist but
        # are not scored (e.g. MetalDAM 'defect') keep their own ids after those (they still count as errors for
        # whatever is predicted on them, as in the benchmark); 255 stays 255 (not scored at all).
        lut = np.full(256, 255, np.uint8)
        others = [g for g in range(255) if g not in use]
        for j, g in enumerate(use + others):
            lut[g] = j
        lut[255] = 255
        t2 = lut[truth]
        save_png(fc.as_u8(img), out / "images" / f"{u}.png")
        save_png(new, out / "scribbles" / f"{u}.png")
        save_png(t2, out / "truth" / f"{u}.png")
        th = Image.fromarray(fc.as_u8(img)); th.thumbnail((256, 256)); th = th.convert("RGB")
        (out / "thumbs").mkdir(parents=True, exist_ok=True); th.save(out / "thumbs" / f"{u}.jpg", quality=85)
        for m, b in TOKEN_MODELS.items():
            try:
                T, crop, px = ff._tokens(it, b)
            except FileNotFoundError:
                print("no tokens", m, u); continue
            pca = ff.dataset_pca(b, by_ds[ds])
            D = T.shape[-1]
            X = T.reshape(-1, D)
            X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
            P = ((X - pca["mean"]) @ pca["comp"].T / pca["scale"]).reshape(T.shape[0], T.shape[1], -1)
            f = out / "tokens" / m / f"{u}.npz"; f.parent.mkdir(parents=True, exist_ok=True)
            hw = crop if px > 0 else truth.shape
            np.savez_compressed(f, grid=P.astype(np.float16), crop_hw=np.array(hw))
            fp = out / "pca" / m / f"{ds}.npz"
            if not fp.exists():
                fp.parent.mkdir(parents=True, exist_ok=True)
                np.savez(fp, mean=pca["mean"].astype(np.float32), comp=pca["comp"].astype(np.float32), scale=pca["scale"])
        manifests[priv].append(dict(
            uid=u, dataset=ds, dataset_name=DATASET_NAME[ds], image=fc.stem(it), group=it["group"],
            set=f"{DATASET_NAME[ds]}: {it['group']}" if ds in ("UHCS_tune", "DoITPoMS") else DATASET_NAME[ds],
            height=int(truth.shape[0]), width=int(truth.shape[1]), colour=img.ndim == 3,
            phases=[names[g] if g < len(names) else str(g) for g in use], n_phases=len(use),
            scribble_source=fc.scribble_source(u), gt_override=it.get("gt_override", ""),
            not_scored_px=int((t2 == 255).sum()), licence=LICENCE[ds], private=priv))
        print("wrote", u, "private" if priv else "")
    for priv, m in manifests.items():
        if m:
            outs[priv].mkdir(parents=True, exist_ok=True)
            (outs[priv] / "manifest.json").write_text(json.dumps(dict(version=1, images=m), indent=1))


if __name__ == "__main__":
    main()

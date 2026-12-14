"""The bundled example micrographs.

Two folders with the same layout (built by tools/build_examples.py, described there):
  examples/           datasets whose licence allows sharing (UHCS, Super, Ni-WC: CC BY 4.0; DoITPoMS: CC BY-NC-SA 4.0)
  private examples    MetalDAM (CC BY-NC-ND 4.0, no modified copies may be shared). They live in a private Hugging
                      Face dataset; the app downloads them at start-up only if it has a token that can read it
                      (HF_TOKEN, set as a secret on the Space). Without one, the MetalDAM examples are simply absent.

Each manifest entry: uid, dataset, dataset_name, image, group, set (images in one set share their phases, so they
can go to the Transfer tab together), height, width, colour, phases (names of phases 1..n), scribble_source,
licence, and after tools/precompute.py: gain and precomputed (default-settings results for an instant first view).
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "examples"
PRIVATE_REPO = os.environ.get("FRACSEG_PRIVATE_EXAMPLES", "")        # e.g. "user/fraction-demo-private-examples"
PRIVATE_LOCAL = ROOT / "examples_private"


def _private_dir() -> Path | None:
    if (PRIVATE_LOCAL / "manifest.json").exists():
        return PRIVATE_LOCAL
    if PRIVATE_REPO and os.environ.get("HF_TOKEN"):
        try:
            from huggingface_hub import snapshot_download
            return Path(snapshot_download(PRIVATE_REPO, repo_type="dataset", token=os.environ["HF_TOKEN"]))
        except Exception as e:      # wrong token / no access: run without them
            print(f"[examples] private examples not available: {e}")
    return None


@lru_cache(1)
def catalogue() -> dict[str, dict]:
    """uid -> manifest entry (with 'root': its folder), sorted best gain first when gains are known."""
    out = {}
    for d in (PUBLIC, _private_dir()):
        if d is None or not (d / "manifest.json").exists():
            continue
        for e in json.loads((d / "manifest.json").read_text())["images"]:
            out[e["uid"]] = dict(e, root=str(d))
    return dict(sorted(out.items(), key=lambda kv: -kv[1].get("gain", -9)))


def _png(f: Path) -> np.ndarray:
    return np.asarray(Image.open(f))


def load(uid: str):
    """Image (float32 [0, 1]), scribbles, truth for one example."""
    e = catalogue()[uid]
    r = Path(e["root"])
    img = _png(r / "images" / f"{uid}.png").astype(np.float32) / 255
    return img, _png(r / "scribbles" / f"{uid}.png").astype(np.uint8), _png(r / "truth" / f"{uid}.png").astype(np.uint8)


def thumb(uid: str) -> str:
    return str(Path(catalogue()[uid]["root"]) / "thumbs" / f"{uid}.jpg")


def tokens_root(uid: str) -> Path:
    return Path(catalogue()[uid]["root"])


def pca_file(model: str, dataset: str) -> str | None:
    for e in catalogue().values():
        if e["dataset"] == dataset:
            f = Path(e["root"]) / "pca" / model / f"{dataset}.npz"
            return str(f) if f.exists() else None
    return None


def precomputed(uid: str) -> dict | None:
    """Default-settings results stored by tools/precompute.py: {'maps': {...}, 'record': {...}} or None."""
    e = catalogue()[uid]
    f = Path(e["root"]) / "precomputed" / f"{uid}.npz"
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=False)
    rec = json.loads(str(z["record"]))
    rec["maps"] = {k[4:]: z[k] for k in z.files if k.startswith("map_")}
    return rec


def sets() -> dict[str, list[str]]:
    """Set name -> uids (images whose phases match, for the Transfer tab)."""
    out: dict[str, list[str]] = {}
    for u, e in catalogue().items():
        out.setdefault(e["set"], []).append(u)
    return out

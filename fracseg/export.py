"""Export: overlays and label masks as PNG, the side-by-side figure, the metrics table as CSV and the run settings as
JSON (so a run can be reproduced), all in one zip.

Label masks are indexed (palette) PNGs: pixel value = phase number (0 = none), shown in the phase colours.
"""
from __future__ import annotations

import io
import json
import re
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import metrics as mt

METHOD_TITLE = {"plain": "without fraction guidance", "G1": "with fraction guidance (G1 P-tile)",
                "G2": "with fraction guidance (G2 Sinkhorn)", "G3": "with fraction guidance (G3 graph cut + pull)"}


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_")


def png_bytes(a: np.ndarray) -> bytes:
    b = io.BytesIO()
    Image.fromarray(a).save(b, format="PNG", optimize=True)
    return b.getvalue()


def label_png(lab: np.ndarray) -> bytes:
    im = Image.fromarray(lab.astype(np.uint8), mode="P")
    pal = [0, 0, 0]
    for c in mt.CLASS_COLOURS:
        pal += list(c)
    im.putpalette(pal + [0] * (768 - len(pal)))
    b = io.BytesIO()
    im.save(b, format="PNG", optimize=True)
    return b.getvalue()


def _font(size):
    for f in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def side_by_side(panels: list[tuple[str, np.ndarray]], width: int = 700) -> np.ndarray:
    """Panels (title, RGB uint8) next to each other, each scaled to `width` px wide, with titles above."""
    ims = []
    for title, a in panels:
        im = Image.fromarray(a)
        im = im.resize((width, max(1, round(im.height * width / im.width))), Image.NEAREST)
        ims.append((title, im))
    H = max(i.height for _, i in ims) + 44
    out = Image.new("RGB", (width * len(ims) + 10 * (len(ims) - 1), H), "white")
    d = ImageDraw.Draw(out)
    f = _font(22)
    for j, (title, im) in enumerate(ims):
        x = j * (width + 10)
        out.paste(im, (x, 44))
        d.text((x + 4, 8), title, fill="black", font=f)
    return np.asarray(out)


def build_zip(items, result: dict, settings_json: str, table_csv: str, what: list[str], which: list[int]) -> bytes:
    """items/result as returned by the app's run; what = parts to include; which = image indices to include."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        if "Settings JSON" in what:
            z.writestr("settings.json", settings_json)
        if "Metrics CSV" in what:
            z.writestr("metrics.csv", table_csv)
        for i in which:
            it, rec = items[i], result["per_image"][i]
            stem = f"{i + 1:02d}_{safe(it.name)}"
            ign = ~it.ok if it.truth is not None else None
            for m, lab in rec["maps"].items():
                tag = "unguided" if m == "plain" else f"guided_{m}"
                if "Prediction overlays" in what:
                    z.writestr(f"{stem}/{tag}_overlay.png", png_bytes(mt.overlay(it.img, lab, ignore=ign)))
                if "Label masks (indexed PNG)" in what:
                    z.writestr(f"{stem}/{tag}_labels.png", label_png(lab))
                if "Error maps (every phase)" in what and it.truth is not None:
                    for c in result["classes"]:
                        g = result["smap"].get(c, -1)
                        if g >= 0:
                            z.writestr(f"{stem}/{tag}_error_phase{c}.png", png_bytes(mt.error_map(lab, it.truth, c, g)))
            if "Ground-truth overlays" in what and it.truth is not None:
                z.writestr(f"{stem}/ground_truth_overlay.png",
                           png_bytes(mt.overlay(it.img, mt.gt_as_classes(it.truth, result["smap"]), ignore=ign)))
            if "Side-by-side figure" in what:
                panels = [(METHOD_TITLE.get(m, m).capitalize(), mt.overlay(it.img, lab, ignore=ign))
                          for m, lab in rec["maps"].items()]
                z.writestr(f"{stem}/side_by_side.png", png_bytes(side_by_side(panels)))
        z.writestr("README.txt", "Fraction-guided few-shot segmentation demo export.\n"
                   "settings.json reproduces the run (load it in fracseg.settings.Settings.from_json).\n"
                   "Label masks: pixel value = phase number, 0 = none. Error maps: green = true positive, "
                   "red = false negative, orange = false positive, grey = true negative, dark = not scored.\n")
    return buf.getvalue()


def settings_with_meta(s, items, result) -> str:
    d = json.loads(s.to_json())
    d["_images"] = [dict(name=it.name, example=it.uid) for it in items]
    d["_phases_scribbled"] = result["classes"]
    return json.dumps(d, indent=2)

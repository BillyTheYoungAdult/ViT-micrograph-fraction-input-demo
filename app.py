"""Fraction-guided few-shot segmentation: the demo app (Gradio).

Run locally:      python app.py                 (then open http://127.0.0.1:7860)
On a HF Space:    this file is the Space's entry point; ZeroGPU runs the deep models, everything else is CPU.
Options (environment variables):
  FRACSEG_PASSWORD   if set, the app asks for it (any user name) before opening
  FRACSEG_SHARE=1    also make a temporary public gradio.live link (Colab / a live meeting)
  HF_TOKEN + FRACSEG_PRIVATE_EXAMPLES   read the MetalDAM examples from a private HF dataset (see fracseg/examples.py)

Layout (spec, 14 Dec 2026): two tabs, Segment (one image) and Transfer (several images), with the same layout:
  top:    image view with the scribbles (left) | control panel (right): image selection, paint menu,
          pipeline menu (steps in the order they run) with the Run button and the progress tracker
  below:  results (without vs with fraction guidance), data for the whole image set, export.
Every menu is collapsible and the page is navigated by scrolling.

The code is split into: helpers (image loading, overlays, captions), the run (a background thread plus a loop that
updates the progress tracker), and build_tab(), which lays out one tab and wires its events.
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

import gradio as gr  # noqa: E402

from fracseg import examples as ex, export, features as fx, metrics as mt, pipeline, runner  # noqa: E402
from fracseg.pipeline import Item  # noqa: E402
from fracseg.settings import (COMPARE, GUIDANCE, MODELS, N_CLASSES_MAX, SMOOTHING, SUPERPIXELS, Settings,  # noqa: E402
                              default_upsampling, resolve_fractions)

ROOT = Path(__file__).resolve().parent
TMP = Path(tempfile.mkdtemp(prefix="fracseg_"))
MAX_SIDE = 1024
MAX_TRANSFER = 12
ON_ZEROGPU = bool(os.environ.get("SPACES_ZERO_GPU"))
GPU_WAIT_S = float(os.environ.get("FRACSEG_GPU_WAIT", "45"))   # give up on the GPU queue after this (ZeroGPU only)

# ---------------------------------------------------------------------------------------------------- GPU step
try:
    import spaces
    _gpu = spaces.GPU(duration=60)
except Exception:          # not on a Space: a no-op decorator
    def _gpu(f):
        return f


@_gpu
def gpu_deep(model: str, upsampling: str, imgs: list) -> list:
    """The only function that uses the GPU: deep features for the images (ZeroGPU gives it a GPU for <= 60 s)."""
    return runner.cpu_deep(model, upsampling, imgs)


class UseClassical(Exception):
    """Raised when the GPU is not available in time; the run then repeats with classical features on the CPU."""


def make_deep_provider(prog: dict):
    def provider(items, model):
        s_up = prog["settings"].upsampling

        def call(model_, up_, imgs):
            for _ in imgs:
                fx.get_model(model_)          # load (and download) on the CPU first, outside the GPU time
                break
            if not ON_ZEROGPU:
                prog.update(stage=f"Extracting features ({'GPU' if fx.device() == 'cuda' else 'CPU'})")
                return gpu_deep(model_, up_, imgs)
            prog.update(stage="Waiting for GPU availability, then extracting features")
            box = {}
            th = threading.Thread(target=lambda: box.update(r=_try(gpu_deep, model_, up_, imgs)), daemon=True)
            th.start()
            th.join(GPU_WAIT_S)
            r = box.get("r")
            if r is None or isinstance(r, Exception):
                raise UseClassical(f"{r}" if isinstance(r, Exception) else f"no GPU within {GPU_WAIT_S:.0f} s")
            return r
        return runner.get_deep(items, model, s_up if model == prog["settings"].model else "bilinear", call)
    return provider


def _try(f, *a):
    try:
        return f(*a)
    except Exception as e:      # e.g. the visitor's daily ZeroGPU quota is used up
        return e


# ---------------------------------------------------------------------------------------------------- images
def file_url(path: Path | str) -> str:
    return f"/gradio_api/file={path}"


def to_float(im: Image.Image) -> np.ndarray:
    """PIL image -> float32 [0, 1]; colour stays colour unless all channels are equal."""
    if im.mode in ("I;16", "I;16B", "I"):
        a = np.asarray(im, np.float32)
        a = (a - a.min()) / max(a.max() - a.min(), 1)
        return a
    a = np.asarray(im.convert("RGB"), np.float32) / 255
    if np.allclose(a[..., 0], a[..., 1]) and np.allclose(a[..., 1], a[..., 2]):
        return a[..., 0]
    return a


def fit_size(a: np.ndarray, how: str) -> np.ndarray:
    H, W = a.shape[:2]
    if max(H, W) <= MAX_SIDE:
        return a
    if how.startswith("Centre"):
        h, w = min(H, MAX_SIDE), min(W, MAX_SIDE)
        y, x = (H - h) // 2, (W - w) // 2
        return a[y:y + h, x:x + w]
    f = MAX_SIDE / max(H, W)
    im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    im = im.resize((max(1, round(W * f)), max(1, round(H * f))), Image.LANCZOS)
    return np.asarray(im, np.float32) / 255


def item_key(it: Item) -> str:
    return it.uid or ("up_" + fx.image_key(it.img)[:16])


def canvas_value(items: list[Item], cur: int = 0, reset: bool = False) -> str:
    """JSON for the image view: image and scribble URLs, sizes and phase names."""
    ims = []
    for it in items:
        k = item_key(it)
        if it.uid:
            r = ex.tokens_root(it.uid)
            src = file_url(r / "images" / f"{it.uid}.png")
        else:
            f = TMP / f"{k}.png"
            if not f.exists():
                Image.fromarray(fx.as_u8(it.img)).save(f)
            src = file_url(f)
        scr = None
        if it.scrib is not None and it.scrib.any():
            f = TMP / f"{k}_scrib_{fx.image_key(it.scrib)[:8]}.png"
            if not f.exists():
                Image.fromarray(it.scrib).save(f)
            scr = file_url(f)
        ims.append(dict(key=k, name=it.name, src=src, scrib=scr, w=int(it.img.shape[1]), h=int(it.img.shape[0])))
    names = items[0].gt_names if items and items[0].gt_names else []
    return json.dumps(dict(nonce=f"{time.time():.6f}", images=ims, cur=cur, names=names,
                           reset_keys=[i["key"] for i in ims] if reset else []))


def decode_scribbles(js: str, items: list[Item]) -> int:
    """Put the browser's scribbles into the items. Returns the image index shown in the image view."""
    try:
        d = json.loads(js or "{}")
    except json.JSONDecodeError:
        return 0
    sc = d.get("scribbles", {})
    for it in items:
        k = item_key(it)
        if k not in sc:
            continue
        if not sc[k]:
            it.scrib = np.zeros(it.img.shape[:2], np.uint8)
            continue
        raw = base64.b64decode(sc[k].split(",", 1)[1])
        a = np.asarray(Image.open(io.BytesIO(raw)))
        a = a[..., 0] if a.ndim == 3 else a
        it.scrib = np.where(a <= N_CLASSES_MAX, a, 0).astype(np.uint8)
    return int(d.get("cur", 0) or 0)


# ---------------------------------------------------------------------------------------------------- HTML bits
CANVAS_HTML = """
<div class="fs-canvas" data-fstab="__TAB__">
  <div class="fs-stage"><canvas class="fs-img"></canvas><canvas class="fs-ov"></canvas></div>
  <div class="fs-hud"></div>
  <div class="fs-nav"><button data-act="prev">&#9664; previous</button><span class="fs-count"></span>
       <button data-act="next">next &#9654;</button></div>
  <div class="fs-tools"><button data-act="fit">fit image</button>
       <span class="fs-tip">Left-drag: paint · Right-drag or Shift-drag: pan · Ctrl + wheel: zoom ·
       keys 1-6 phase, E eraser, [ ] brush, Ctrl+Z undo</span></div>
</div>"""
CANVAS_JS = """
const tab = "__TAB__";
const go = () => { if (window.FS) window.FS.attach(tab, element, props.value); else setTimeout(go, 100); };
go();
watch('value', () => go());
const nav = () => { if (window.FS && window.FS.tabs[tab]) window.FS.tabs[tab].onNav = (i) => { trigger('change'); }; else setTimeout(nav, 200); };
nav();
"""
PAINT_JS = """
const tab = "__TAB__";
element.addEventListener('click', e => {
  const b = e.target.closest('[data-cls],[data-paint]'); if (!b || !window.FS) return;
  const t = b.closest('.fs-paint').dataset.tab;
  if (b.dataset.cls !== undefined) window.FS.setClass(t, +b.dataset.cls);
  else if (b.dataset.paint === 'clear') window.FS.clear(t);
  else if (b.dataset.paint === 'reset') window.FS.resetExample(t);
  else if (b.dataset.paint === 'undo') window.FS.undoLast(t);
});
element.addEventListener('input', e => {
  if (!window.FS) return;
  const t = e.target.closest('.fs-paint').dataset.tab;
  if (e.target.classList.contains('fs-brush')) window.FS.setBrush(t, +e.target.value);
  if (e.target.classList.contains('fs-alpha')) window.FS.setAlpha(t, e.target.value / 100);
});
const sync = () => { if (window.FS) { window.FS.paintMenuSync(tab); window.FS.counts(tab); } };
sync(); watch('value', sync);
"""


def paint_html(tab: str, names: list[str]) -> str:
    rows = []
    for k in range(1, N_CLASSES_MAX + 1):
        nm = names[k - 1] if k <= len(names) else ""
        lab = f"Phase {k}" + (f": {nm}" if nm else "")
        rows.append(f'<div class="fs-cls" data-cls="{k}"><span class="fs-sw" style="background:{ex_colour(k)}"></span>'
                    f'{lab}<span class="fs-n" data-count="{k}"></span></div>')
    rows.append('<div class="fs-cls" data-cls="0"><span class="fs-sw fs-eraser"></span>Eraser (E)</div>')
    return (f'<div class="fs-paint" data-tab="{tab}">' + "".join(rows) +
            '<div class="fs-row">Brush <b class="fs-bval">8</b> px <input class="fs-brush" type="range" min="1" max="60" value="8"></div>'
            '<div class="fs-row">Scribble opacity <input class="fs-alpha" type="range" min="0" max="100" value="70"></div>'
            '<div class="fs-row"><button data-paint="undo">Undo</button> <button data-paint="clear">Clear this image</button> '
            '<button data-paint="reset">Restore example scribbles</button></div></div>')


def ex_colour(k: int) -> str:
    return mt.CLASS_HEX[k - 1]


def tracker_html(stage: str, frac: float, elapsed: float, detail: str = "", error: bool = False) -> str:
    col = "#c0392b" if error else "#4c8bf5"
    return (f'<div class="fs-track"><div class="fs-stage-l"><b>{stage}</b> <span>{detail}</span>'
            f'<span class="fs-time">{elapsed:5.1f} s</span></div>'
            f'<div class="fs-bar"><div style="width:{100 * frac:.0f}%;background:{col}"></div></div></div>')


CSS = """
.fs-canvas{position:relative;border:1px solid var(--border-color-primary);border-radius:8px;background:#1e1f22}
.fs-stage{position:relative;height:620px;overflow:hidden;cursor:crosshair;user-select:none;touch-action:none}
.fs-stage canvas{position:absolute;left:0;top:0;image-rendering:pixelated}
.fs-hud{position:absolute;left:8px;top:6px;background:rgba(0,0,0,.6);color:#eee;padding:4px 8px;border-radius:6px;font-size:13px;pointer-events:none}
.fs-nav{display:none;gap:10px;align-items:center;justify-content:center;padding:6px;color:#eee}
.fs-nav button,.fs-tools button,.fs-paint button{background:#3a3d44;color:#eee;border:1px solid #555;border-radius:6px;padding:3px 10px;cursor:pointer}
.fs-tools{padding:4px 8px;color:#bbb;font-size:12px;display:flex;gap:10px;align-items:center}
.fs-tip,.fs-count{color:#ccc !important;font-size:13px}
.fs-canvas button,.fs-paint button{font-size:13px !important;font-weight:normal !important;line-height:1.3 !important}
#col_canvas_seg,#col_canvas_tr{position:sticky;top:8px;align-self:flex-start}
.fs-paint{display:flex;flex-direction:column;gap:3px}
.fs-cls{display:flex;align-items:center;gap:8px;padding:3px 6px;border-radius:5px;cursor:pointer}
.fs-cls.sel{outline:2px solid var(--color-accent)}
.fs-sw{width:18px;height:18px;border-radius:3px;border:1px solid #000;display:inline-block}
.fs-eraser{background:repeating-linear-gradient(45deg,#888 0 3px,#333 3px 6px)}
.fs-n{margin-left:auto;opacity:.7;font-size:12px}
.fs-row{display:flex;gap:8px;align-items:center;margin-top:4px}
.fs-row input[type=range]{flex:1}
.fs-track{border:1px solid var(--border-color-primary);border-radius:8px;padding:8px}
.fs-stage-l{display:flex;gap:8px;align-items:baseline}.fs-time{margin-left:auto;font-variant-numeric:tabular-nums}
.fs-bar{height:10px;background:var(--background-fill-secondary);border-radius:5px;overflow:hidden;margin-top:6px}
.fs-bar div{height:100%;transition:width .3s}
.fs-best{border:3px solid #2e9e5b !important;border-radius:8px}
.fs-phase-lab{min-width:150px}
"""

METRIC_HELP = ("**mIoU** (mean intersection over union): for each phase, the overlap between predicted and true "
               "pixels divided by their union, averaged over phases; 1 = perfect.  \n"
               "**rmIoU** (relative mIoU) = (mIoU − chance) / (ceiling − chance): 0 = no better than random labels "
               "with the true fractions, 1 = the best possible (with superpixels, the best their shapes allow). "
               "It makes images with different numbers of phases comparable.")


# ---------------------------------------------------------------------------------------------------- results
def metric_value(rec, m, metric):
    sc = rec.get("scores", {}).get(m)
    return None if sc is None else sc["rmiou" if metric == "rmIoU" else "miou"]


def caption(rec, m, result, names, metric) -> str:
    v = metric_value(rec, m, metric)
    head = (f"**{metric} {v:.3f}**" if v is not None and v == v else "*no ground truth: no score*")
    if m != "plain":
        v0 = metric_value(rec, "plain", metric)
        if v is not None and v0 is not None:
            head += f" ({v - v0:+.3f} vs unguided)"
        t = rec.get("seconds_guidance", {}).get(m)
        if t is not None:
            head += f" · guidance {t:.1f} s"
    lines = ["| phase | target | predicted | true |", "|---|---|---|---|"]
    for j, c in enumerate(result["classes"]):
        nm = names[c - 1] if c - 1 < len(names) else ""
        tg = rec["target"][j] * 100 if rec.get("target") else None
        tr = rec["true_fractions"][j] * 100 if rec.get("true_fractions") else None
        pr = rec["fractions"][m][j] * 100
        f = lambda x: "–" if x is None else f"{x:.1f} %"
        lines.append(f"| <span style='color:{ex_colour(c)}'>■</span> {c} {nm} | {f(tg)} | {f(pr)} | {f(tr)} |")
    return head + "\n\n" + "\n".join(lines)


def render(state, overlay, phase, metric, idx):
    """Updates for the result panels (4 image slots + 4 captions + header)."""
    res = state.get("result") if state else None
    blank = ([gr.update(value=None) for i in range(4)] + [gr.update(value="") for i in range(4)]
             + ["*Press Run (or choose an example) to see results.*"] + [gr.update(visible=i < 2) for i in range(4)])
    if not res:
        return blank
    items = state["items"]
    idx = int(min(max(idx - 1, 0), len(res["per_image"]) - 1))
    it, rec = items[idx], res["per_image"][idx]
    names = it.gt_names
    ign = ~it.ok if it.truth is not None else None
    order = list(rec["maps"].keys())
    imgs, caps = [], []
    for m in order:
        lab = rec["maps"][m]
        if overlay == "Ground truth" and it.truth is not None:
            pic = mt.overlay(it.img, mt.gt_as_classes(it.truth, res["smap"]), ignore=ign)
        elif overlay == "Error map" and it.truth is not None and phase:
            c = int(str(phase).split(":")[0])
            pic = mt.error_map(lab, it.truth, c, res["smap"].get(c, -1))
        else:
            pic = mt.overlay(it.img, lab, ignore=ign)
        imgs.append((export.METHOD_TITLE[m].capitalize(), pic))
        caps.append(caption(rec, m, res, names, metric))
    out_i = [gr.update(value=imgs[i][1], label=imgs[i][0], elem_classes=["fs-best"] if i == 1 else [])
             if i < len(imgs) else gr.update(value=None) for i in range(4)]
    out_c = [gr.update(value=caps[i]) if i < len(caps) else gr.update(value="") for i in range(4)]
    cols = [gr.update(visible=i < len(imgs)) for i in range(4)]
    hdr = f"### {it.name}" + ("" if rec["scribbled"] else "  \n*No scribbles on this image: it was segmented by the "
                                                          "classifier trained on the scribbled images (transfer).*")
    if state.get("precomputed"):
        hdr += "  \n*Precomputed with the default settings. Press Run to recompute with the current settings.*"
    if res.get("banner"):
        hdr += f"  \n**{res['banner']}**"
    return out_i + out_c + [hdr] + cols


def data_table(state, metric):
    import pandas as pd
    res = state.get("result") if state else None
    if not res:
        return pd.DataFrame()
    rows = []
    for it, rec in zip(state["items"], res["per_image"]):
        r = {"image": it.name, "scribbled": "yes" if rec["scribbled"] else "no (transfer)"}
        for m in rec["maps"]:
            v = metric_value(rec, m, metric)
            r[f"{metric} {'unguided' if m == 'plain' else m}"] = None if v is None else round(v, 4)
        for m in rec["maps"]:
            if m != "plain" and metric_value(rec, m, metric) is not None:
                r[f"change {m}"] = round(metric_value(rec, m, metric) - metric_value(rec, "plain", metric), 4)
        ref = rec.get("true_fractions") or rec.get("target")
        if ref:
            for m in rec["maps"]:
                err = np.abs(np.array(rec["fractions"][m]) - np.array(ref)) * 100
                for j, c in enumerate(res["classes"]):
                    r[f"frac err {'unguided' if m == 'plain' else m} ph{c} (pp)"] = round(float(err[j]), 2)
        r["seconds"] = round(rec.get("seconds", 0), 1)
        rows.append(r)
    d = pd.DataFrame(rows)
    num = d.select_dtypes("number")
    if len(d) > 1 and not num.empty:
        summ = [dict({"image": lab, "scribbled": ""}, **getattr(num, fn)().round(4).to_dict())
                for lab, fn in (("median", "median"), ("mean", "mean"), ("best", "max"), ("worst", "min"))]
        d = pd.concat([d, pd.DataFrame(summ)], ignore_index=True)
    return d


# ---------------------------------------------------------------------------------------------------- settings from UI
SETTING_KEYS = ["model", "upsampling", "superpixels", "slic_region_px", "slic_compactness", "kmeans_k", "rf_trees",
                "rf_depth", "smoothing", "gauss_sigma", "majority_radius", "crf_sxy", "crf_srgb", "crf_weight",
                "crf_iters", "guidance", "compare", "use_true_fractions"]


def settings_from(vals: list) -> Settings:
    d = dict(zip(SETTING_KEYS, vals[:len(SETTING_KEYS)]))
    fr = vals[len(SETTING_KEYS):]
    pct, unc, bal = fr[0::3], fr[1::3], fr[2::3]
    inv = {v: k for k, v in MODELS.items()}
    d["model"] = inv.get(d["model"], d["model"])
    d["upsampling"] = "vulture" if str(d["upsampling"]).startswith("Vulture") else "bilinear"
    d["superpixels"] = {v: k for k, v in SUPERPIXELS.items()}.get(d["superpixels"], "none")
    d["smoothing"] = {v: k for k, v in SMOOTHING.items()}.get(d["smoothing"], "off")
    g = {v: k for k, v in GUIDANCE.items()}.get(d["guidance"], "off")
    d["guidance"] = g
    d["compare"] = {v: k for k, v in COMPARE.items()}.get(d["compare"], "selected")
    if g == "off":
        d["compare"] = "off"
    s = Settings(**{k: v for k, v in d.items() if k in Settings.__dataclass_fields__})
    s.fractions = [None if (p is None or p == "") else float(p) for p in pct]
    s.uncertainty = [float(u or 0) for u in unc]
    s.balance = [bool(b) for b in bal]
    return s


# ---------------------------------------------------------------------------------------------------- the run
def run_generator(tab, scrib_json, state, *vals):
    """Generator: yields progress-tracker updates while the run goes on in a thread, then the results."""
    n_out = 18      # tracker, state, 4 images, 4 captions, header, 4 columns, phase list, image slider, table
    skip = [gr.skip()] * (n_out - 1)
    t0 = time.perf_counter()
    if not state or not state.get("items"):
        yield [tracker_html("Choose an image first", 0, 0, error=True)] + skip
        return
    s = settings_from(list(vals[:-4]))
    overlay, phase, metric, _ = vals[-4:]
    items = state["items"]
    cur = decode_scribbles(scrib_json, items)
    err = pipeline.check(items, s)
    if err:
        gr.Warning(err)
        yield [tracker_html("Cannot run: " + err, 0, 0, error=True)] + skip
        return
    if not s.use_true_fractions:
        cls = sorted(set(np.concatenate([np.unique(i.scrib) for i in items if i.scribbled]).tolist()) - {0})
        if resolve_fractions(s, cls)[0] is None:      # no fractions typed: unguided only
            s = _no_guidance(s)
    prog = dict(stage="Starting", frac=0.0, detail="", settings=s)
    box = {}

    def work():
        def cb(stage, frac, detail):
            prog.update(stage=stage, frac=frac, detail=detail)
        try:
            try:
                r = pipeline.run(items, s, make_deep_provider(prog), cb)
            except UseClassical as e:
                prog.update(stage="GPU not available: switching to classical features on the CPU")
                s3 = Settings(**{**s.__dict__, "model": "classical"})
                prog["settings"] = s3
                r = pipeline.run(items, s3, make_deep_provider(prog), cb)
                r["banner"] = (f"The GPU was not available ({e}), so this run used classical features on the CPU. "
                               "Try again in a minute for the deep model.")
            box["r"] = r
        except Exception as e:     # show the error in the tracker instead of failing silently
            import traceback
            traceback.print_exc()
            box["e"] = e

    th = threading.Thread(target=work, daemon=True)
    th.start()
    n = len(items)
    while th.is_alive():
        th.join(0.4)
        yield [tracker_html(prog["stage"], prog["frac"], time.perf_counter() - t0,
                            prog["detail"] + (f" · batch of {n}" if n > 1 else ""))] + skip
    el = time.perf_counter() - t0
    if "e" in box:
        yield [tracker_html(f"Error: {box['e']}", 1, el, error=True)] + skip
        return
    res = box["r"]
    state = dict(state, result=res, precomputed=False, settings=s)
    names = items[0].gt_names
    phases = [f"{c}: {names[c - 1] if c - 1 < len(names) else 'phase'}" for c in res["classes"]]
    idx = min(cur + 1, n)
    rend = render(state, overlay, phases[0] if phases else None, metric, idx)
    yield ([tracker_html("Done", 1, el, f"{n} image{'s' if n > 1 else ''}")] + [state] + rend +
           [gr.update(choices=phases, value=phases[0] if phases else None),
            gr.update(maximum=max(n, 2), value=idx, visible=n > 1), data_table(state, metric)])


def _no_guidance(s: Settings) -> Settings:
    s = Settings(**s.__dict__)
    s.guidance, s.compare, s.use_true_fractions = "off", "off", False
    s.fractions, s.balance = [None] * N_CLASSES_MAX, [False] * N_CLASSES_MAX
    return s


# ---------------------------------------------------------------------------------------------------- loading images
def load_examples(uids, policy="every image"):
    items = []
    for j, u in enumerate(uids):
        it = runner.example_item(u)
        if policy == "first image only" and j > 0 or policy == "none":
            it.scrib = None
        items.append(it)
    return items


def load_uploads(files, how):
    items = []
    for f in files or []:
        p = f if isinstance(f, str) else getattr(f, "name", None) or f["path"]
        try:
            a = fit_size(to_float(Image.open(p)), how)
        except Exception as e:
            gr.Warning(f"Could not read {Path(p).name}: {e}")
            continue
        items.append(Item(name=Path(p).name, img=a, scrib=None, truth=None, use=[], gt_names=[]))
    return items


def precomputed_state(uid: str):
    pre = ex.precomputed(uid)
    if pre is None:
        return None
    return dict(classes=pre["classes"], smap={int(k): v for k, v in pre["smap"].items()},
                per_image=[dict(pre["per_image"], maps=pre["maps"])], seconds={}, notes=[], methods=["G3"])


def true_fraction_rows(items: list[Item]):
    """For examples: each phase's true fraction (shown greyed in the fraction boxes when 'use true' is ticked)."""
    if not items or items[0].truth is None or items[0].scrib is None:
        return None
    it = items[0]
    cls = sorted(set(np.unique(it.scrib).tolist()) - {0})
    smap = mt.scribble_to_gt([it.scrib], [it.truth])
    f = mt.true_fractions(it.truth, cls, smap)
    return {c: round(float(v) * 100, 1) for c, v in zip(cls, f)}


# ---------------------------------------------------------------------------------------------------- one tab
def build_tab(tab: str):
    """Lay out one tab (tab = 'seg' or 'tr') and wire its events."""
    transfer = tab == "tr"
    cat = ex.catalogue()
    state = gr.State({})
    scrib_box = gr.Textbox(visible=False)
    nav_box = gr.Number(visible=False)

    if transfer:
        gr.Markdown("**Transfer.** Choose several images and scribble on as many or as few of them as you like. "
                    "The classifier trains on the scribbles from every scribbled image, then labels all the chosen "
                    "images, including those with no scribbles. Images without scribbles are segmented by the "
                    "classifier trained on the scribbled ones; their results show how well the labels transfer. "
                    "A phase number means the same phase in every image.")
    with gr.Row(equal_height=False):
        with gr.Column(scale=3, elem_id=f"col_canvas_{tab}"):
            with gr.Group(elem_classes=[]) as _:
                canvas = gr.HTML(value=canvas_value([]), html_template=CANVAS_HTML.replace("__TAB__", tab),
                                 js_on_load=CANVAS_JS.replace("__TAB__", tab),
                                 elem_id=f"canvas_{tab}", padding=False)
        with gr.Column(scale=2, min_width=360):
            # ---------------- image selection
            with gr.Accordion("1. Image selection", open=True):
                if not transfer:
                    gal = gr.Gallery(value=[(ex.thumb(u), _gal_label(e)) for u, e in cat.items()], columns=4, height=300,
                                     allow_preview=False, label="Examples, sorted by gain from fraction guidance (rmIoU, best first)",
                                     show_label=True)
                else:
                    sets = ex.sets()
                    set_dd = gr.Dropdown(list(sets), value=_best_set(sets), label="Example set (images whose phases match)")
                    pick = gr.CheckboxGroup(choices=_set_choices(sets, _best_set(sets)),
                                            value=[c[1] for c in _set_choices(sets, _best_set(sets))][:6],
                                            label="Images in this set (up to 12)")
                    policy = gr.Radio(["first image only", "every image", "none"], value="first image only",
                                      label="Load the example scribbles on",
                                      info="'First image only' shows transfer: the others are segmented by the "
                                           "classifier trained on the first image's scribbles.")
                up = gr.File(file_count="multiple", file_types=["image"], label="…or upload your own image(s)",
                             height=90)
                how = gr.Radio(["Centre-crop to 1024 px", "Downscale to 1024 px"], value="Downscale to 1024 px",
                               label="Images larger than 1024 px")
                if transfer:
                    load_btn = gr.Button("Load these images", variant="secondary")
            # ---------------- paint
            with gr.Accordion("2. Paint", open=True):
                paint = gr.HTML(value=paint_html(tab, []), js_on_load=PAINT_JS.replace("__TAB__", tab), elem_id=f"paint_{tab}")
            # ---------------- pipeline
            with gr.Accordion("3. Pipeline (steps in the order they run)", open=True):
                model = gr.Radio(list(MODELS.values()), value=MODELS["sam"], label="1. Features (model)",
                                 info="Deep models run on the GPU; every model is combined with the classical filters.")
                ups = gr.Radio(["Vulture learned upsampler", "Bilinear"], value="Bilinear", label="2. Upsampling",
                               interactive=True, info="Vulture's upsampler only works with the two Vulture models.")
                spx = gr.Radio(list(SUPERPIXELS.values()), value=SUPERPIXELS["none"], label="3. Superpixels",
                               info="Small uniform patches; the classifier then labels whole patches.")
                with gr.Row(visible=False) as slic_row:
                    slic_px = gr.Slider(4, 60, 15, step=1, label="SLIC region size (px)")
                    slic_c = gr.Slider(0.01, 1.0, 0.1, step=0.01, label="SLIC compactness")
                with gr.Row(visible=False) as km_row:
                    km_k = gr.Dropdown([100, 200, 400], value=200, label="k-means clusters (k)",
                                       info="Split into connected pieces: ~2-3k superpixels")
                with gr.Row():
                    trees = gr.Slider(10, 500, 200, step=10, label="4. Random forest: trees")
                    depth = gr.Slider(0, 40, 10, step=1, label="max depth (0 = unlimited)")
                smo = gr.Radio(list(SMOOTHING.values()), value="Off", label="5. Smoothing",
                               info="Smooths artefacts but also blurs details. Same for guided and unguided.")
                with gr.Row(visible=False) as g_row:
                    g_sig = gr.Slider(0.5, 10, 2, step=0.5, label="Gaussian sigma (px)")
                with gr.Row(visible=False) as m_row:
                    m_rad = gr.Slider(1, 15, 3, step=1, label="Majority window radius (px)")
                with gr.Row(visible=False) as c_row:
                    c_sxy = gr.Slider(1, 30, 3, step=1, label="spatial sigma (px)")
                    c_rgb = gr.Slider(2, 60, 13, step=1, label="colour sigma")
                    c_w = gr.Slider(1, 30, 10, step=1, label="weight")
                    c_it = gr.Slider(1, 10, 5, step=1, label="iterations")
                gr.Markdown("**6. Fraction guidance** — optional. Leave every fraction blank to see only the unguided "
                            "result. Either the phases add up to 100 %, or tick one phase as *balance*.")
                use_true = gr.Checkbox(True, label="Use the true fractions (examples with ground truth)",
                                       info="Untick to type your own estimate below.")
                frac_inputs, frac_rows, frac_labels = [], [], []
                for k in range(1, N_CLASSES_MAX + 1):
                    with gr.Row(visible=k <= 3, equal_height=True) as r:
                        lab = gr.Markdown(f"<span style='color:{ex_colour(k)}'>■</span> Phase {k}",
                                          elem_classes=["fs-phase-lab"])
                        p = gr.Number(None, label="%", minimum=0, maximum=100, min_width=70, interactive=False)
                        u = gr.Number(0, label="± pp", minimum=0, maximum=50, min_width=70, interactive=False)
                        b = gr.Checkbox(False, label="balance", min_width=60, interactive=False)
                    frac_inputs += [p, u, b]; frac_rows.append(r); frac_labels.append(lab)
                frac_msg = gr.Markdown("")
                guid = gr.Radio(list(GUIDANCE.values()) + ["Off"], value=GUIDANCE["G3"], label="Guidance method",
                                info="G3 is the only one that uses the ± uncertainty.")
                comp = gr.Radio(list(COMPARE.values())[:2], value=COMPARE["selected"], label="7. Compare")
                run_btn = gr.Button("Run with these settings", variant="primary", size="lg")
                tracker = gr.HTML(tracker_html("Ready", 0, 0))

    # ---------------- results / data / export (full width)
    with gr.Accordion("Results", open=True):
        with gr.Row():
            overlay = gr.Radio(["Prediction", "Ground truth", "Error map"], value="Prediction", label="Overlay",
                               info="Error map for one phase: green = true positive, red = false negative, "
                                    "orange = false positive, grey = true negative.")
            phase_dd = gr.Dropdown([], label="Phase (error map)")
            metric = gr.Radio(["rmIoU", "mIoU"], value="rmIoU", label="Metric")
        gr.Markdown(METRIC_HELP)
        nav = gr.Slider(1, 2, 1, step=1, label="Image", visible=False)
        hdr = gr.Markdown("")
        with gr.Row():
            img_slots, cap_slots, img_cols = [], [], []
            for i in range(4):
                with gr.Column(min_width=280, visible=i < 2) as col:
                    img_slots.append(gr.Image(type="numpy", interactive=False, height=480,
                                              buttons=["fullscreen", "download"]))
                    cap_slots.append(gr.Markdown())
                img_cols.append(col)
    with gr.Accordion("Data for the chosen image set", open=False):
        table = gr.Dataframe(wrap=True)
    with gr.Accordion("Export", open=False):
        what = gr.CheckboxGroup(["Prediction overlays", "Ground-truth overlays", "Error maps (every phase)",
                                 "Label masks (indexed PNG)", "Side-by-side figure", "Metrics CSV", "Settings JSON"],
                                value=["Prediction overlays", "Side-by-side figure", "Metrics CSV", "Settings JSON"],
                                label="Include")
        which = gr.Radio(["All images", "Current image only"], value="All images", label="Images")
        with gr.Row():
            exp_btn = gr.Button("Prepare download")
            all_btn = gr.Button("Download all (everything, every image)")
        exp_file = gr.File(label="Download", interactive=False)

    pipe_ctrls = [model, ups, spx, slic_px, slic_c, km_k, trees, depth, smo, g_sig, m_rad, c_sxy, c_rgb, c_w, c_it,
                  guid, comp, use_true] + frac_inputs
    view_ctrls = [overlay, phase_dd, metric, nav]
    res_outs = img_slots + cap_slots + [hdr] + img_cols

    # ---------------- events: loading images
    def after_load(items, st_extra=None):
        st = dict(items=items, result=None, precomputed=False)
        if st_extra:
            st.update(st_extra)
        names = items[0].gt_names if items else []
        tf = true_fraction_rows(items)
        has_gt = bool(items) and items[0].truth is not None
        n_rows = len(names) if names else N_CLASSES_MAX
        ups_ = []
        for k in range(1, N_CLASSES_MAX + 1):
            ups_.append(gr.update(visible=k <= n_rows))
        labs = [gr.update(value=f"<span style='color:{ex_colour(k)}'>■</span> Phase {k}"
                          + (f": {names[k - 1]}" if k <= len(names) else "")) for k in range(1, N_CLASSES_MAX + 1)]
        fr = []
        for k in range(1, N_CLASSES_MAX + 1):
            v = tf.get(k) if (tf and has_gt) else None
            fr += [gr.update(value=v, interactive=not has_gt), gr.update(value=0, interactive=not has_gt),
                   gr.update(value=False, interactive=not has_gt)]
        res = render(st, "Prediction", None, "rmIoU", 1)
        phases = []
        if st.get("result"):
            phases = [f"{c}: {names[c - 1] if c - 1 < len(names) else 'phase'}" for c in st["result"]["classes"]]
        return ([st, canvas_value(items, 0, reset=True), paint_html(tab, names), gr.update(value=has_gt, interactive=has_gt)]
                + ups_ + labs + fr + res
                + [gr.update(choices=phases, value=phases[0] if phases else None),
                   gr.update(maximum=max(len(items), 2), value=1, visible=len(items) > 1), data_table(st, "rmIoU"),
                   tracker_html("Precomputed result shown" if st.get("precomputed") else "Ready", 1 if st.get("precomputed") else 0, 0),
                   gr.update(value="Prediction", interactive=has_gt)])

    load_outs = ([state, canvas, paint, use_true] + frac_rows + frac_labels + frac_inputs + res_outs +
                 [phase_dd, nav, table, tracker, overlay])

    if not transfer:
        uids = list(cat)

        def pick_example(evt: gr.SelectData):
            uid = uids[evt.index]
            items = load_examples([uid])
            pre = precomputed_state(uid)
            return after_load(items, dict(result=pre, precomputed=pre is not None))
        gal.select(pick_example, None, load_outs, show_progress="hidden")

        def upload_one(files, how_):
            if files and len(files) > 1:
                gr.Warning("For several images, use the Transfer tab. Only the first image was loaded here.")
            items = load_uploads(files[:1] if files else [], how_)
            return after_load(items) if items else [gr.skip()] * len(load_outs)
        up.upload(upload_one, [up, how], load_outs, show_progress="hidden")
        demo_load = (lambda: after_load(load_examples([uids[0]]),
                                        dict(result=precomputed_state(uids[0]),
                                             precomputed=precomputed_state(uids[0]) is not None))) if uids else None
    else:
        set_dd.change(lambda s_: gr.update(choices=_set_choices(ex.sets(), s_),
                                           value=[c[1] for c in _set_choices(ex.sets(), s_)][:6]), set_dd, pick)

        def load_many(chosen, files, pol, how_):
            items = load_examples((chosen or [])[:MAX_TRANSFER], pol) + load_uploads(files, how_)
            if len(items) > MAX_TRANSFER:
                gr.Warning(f"Only the first {MAX_TRANSFER} images were loaded.")
                items = items[:MAX_TRANSFER]
            if not items:
                gr.Warning("Tick some example images or upload images first.")
                return [gr.skip()] * len(load_outs)
            dss = {it.dataset for it in items}
            if len(dss) > 1:
                gr.Warning("These images come from different sets: phase numbers may not mean the same phase in all "
                           "of them, so scores can be misleading.")
            return after_load(items)
        load_btn.click(load_many, [pick, up, policy, how], load_outs, show_progress="hidden")
        demo_load = None

    # ---------------- events: pipeline menu (greying out and showing parameters)
    def on_model(m):
        key = {v: k for k, v in MODELS.items()}[m]
        if key == "classical":
            return gr.update(value="Bilinear", interactive=False, info="Not needed: classical features are already full resolution.")
        if key.startswith("vulture"):
            return gr.update(value="Vulture learned upsampler", interactive=True, info="Vulture's learned upsampler or plain bilinear.")
        return gr.update(value="Bilinear", interactive=False, info="Vulture's upsampler only works with the two Vulture models.")
    model.change(on_model, model, ups)
    spx.change(lambda v: [gr.update(visible=v == SUPERPIXELS["slic"]), gr.update(visible=v == SUPERPIXELS["sam_kmeans"])],
               spx, [slic_row, km_row])
    smo.change(lambda v: [gr.update(visible=v == SMOOTHING["gaussian"]), gr.update(visible=v == SMOOTHING["majority"]),
                          gr.update(visible=v == SMOOTHING["densecrf"])], smo, [g_row, m_row, c_row])

    def on_fractions(st, ut, gd, *fr):
        """Balance tick: only one; its % box is greyed and filled with 100 - the rest. Validates; greys the
        guidance step until a fraction is given."""
        items = (st or {}).get("items", [])
        has_gt = bool(items) and items[0].truth is not None
        pct, unc, bal = list(fr[0::3]), list(fr[1::3]), list(fr[2::3])
        out = []
        if ut and has_gt:
            for k in range(N_CLASSES_MAX):
                out += [gr.update(interactive=False), gr.update(interactive=False), gr.update(interactive=False)]
            msg, any_frac = "Using each image's true fractions (±0 pp).", True
        else:
            bi = [i for i, b in enumerate(bal) if b]
            bi = bi[-1] if bi else None
            rest = 100 - sum(float(p or 0) for i, p in enumerate(pct) if i != bi)
            for k in range(N_CLASSES_MAX):
                if k == bi:
                    out += [gr.update(value=round(rest, 2), interactive=False), gr.update(interactive=True),
                            gr.update(value=True, interactive=True)]
                else:
                    out += [gr.update(interactive=True), gr.update(interactive=True),
                            gr.update(value=False if bi is not None else bal[k], interactive=True)]
            s = Settings(fractions=[None if p in (None, "") else float(p) for p in pct],
                         uncertainty=[float(u or 0) for u in unc], balance=[i == bi for i in range(N_CLASSES_MAX)])
            cls = sorted({c for it in items if it.scrib is not None for c in np.unique(it.scrib).tolist()} - {0})
            if not cls:
                cls = [k + 1 for k in range(N_CLASSES_MAX) if pct[k] not in (None, "") or k == bi]
            t, _, err = resolve_fractions(s, cls)
            any_frac = t is not None
            msg = ("⚠ " + err) if err else ("Fractions OK." if any_frac else "No fractions: only the unguided result will be shown.")
        return out + [msg, gr.update(interactive=any_frac), gr.update(interactive=any_frac and gd != "Off")]
    fr_outs = frac_inputs + [frac_msg, guid, comp]
    for c in frac_inputs:
        c.input(on_fractions, [state, use_true, guid] + frac_inputs, fr_outs, show_progress="hidden")
    use_true.change(on_fractions, [state, use_true, guid] + frac_inputs, fr_outs, show_progress="hidden")
    guid.change(lambda g: gr.update(interactive=g != "Off"), guid, comp)

    # ---------------- events: run
    run_outs = [tracker, state] + res_outs + [phase_dd, nav, table]
    run_btn.click(lambda *a: (yield from run_generator(tab, *a)), [scrib_box, state] + pipe_ctrls + view_ctrls,
                  run_outs, show_progress="hidden", concurrency_limit=2,
                  js=f"(...a) => {{ a[0] = window.FS ? window.FS.dump('{tab}') : ''; return a; }}")

    # ---------------- events: results view
    for c in (overlay, phase_dd, metric, nav):
        c.change(render, [state] + view_ctrls, res_outs, show_progress="hidden")
    metric.change(data_table, [state, metric], table, show_progress="hidden")
    nav.release(lambda i, st: canvas_value(st.get("items", []), int(i) - 1) if st and st.get("items") else gr.skip(),
                [nav, state], canvas, show_progress="hidden")
    canvas.change(lambda i: gr.update(value=int(i) + 1), nav_box, nav, show_progress="hidden",
                  js=f"(x) => [window.FS ? window.FS.cur('{tab}') : 0]")

    # ---------------- events: export
    def do_export(st, wh, wc, idx, everything=False):
        res = (st or {}).get("result")
        if not res:
            gr.Warning("Run first (nothing to export yet).")
            return None
        items = st["items"]
        s = st.get("settings") or Settings()
        tab_csv = data_table(st, "rmIoU").to_csv(index=False)
        if everything:
            wh = ["Prediction overlays", "Ground-truth overlays", "Error maps (every phase)", "Label masks (indexed PNG)",
                  "Side-by-side figure", "Metrics CSV", "Settings JSON"]
        which_i = list(range(len(items))) if (everything or wc == "All images") else [int(idx) - 1]
        z = export.build_zip(items, res, export.settings_with_meta(s, items, res), tab_csv, wh, which_i)
        f = TMP / f"fracseg_export_{time.strftime('%Y%m%d_%H%M%S')}.zip"
        f.write_bytes(z)
        return str(f)
    exp_btn.click(do_export, [state, what, which, nav], exp_file)
    all_btn.click(lambda st, wh, wc, idx: do_export(st, wh, wc, idx, True), [state, what, which, nav], exp_file)
    return demo_load, load_outs


def _gal_label(e):
    g = e.get("gain")
    return (f"{g:+.2f} " if g is not None else "") + f"{e['dataset_name']} {e['image']}"


def _best_set(sets):
    cat = ex.catalogue()
    big = [k for k in sets if len(sets[k]) >= 4] or list(sets)
    return max(big, key=lambda k: np.median([cat[u].get("gain", 0) for u in sets[k]])) if sets else None


def _set_choices(sets, name):
    cat = ex.catalogue()
    return [(f"{cat[u]['image']}" + (f" ({cat[u]['gain']:+.2f})" if "gain" in cat[u] else ""), u) for u in sets.get(name, [])]


# ---------------------------------------------------------------------------------------------------- app
INTRO = """# Fraction-guided few-shot segmentation of micrographs
Paint a few strokes per phase, and a random forest on deep features segments the whole image. If you also know
roughly how much of each phase there is (e.g. from a point count or a phase diagram), **fraction guidance** makes the
segmentation match those fractions, which in our benchmark of 41 micrographs raised rmIoU by about +0.1 at the
median when the estimate was within ~5 percentage points. The example on the left opens already segmented:
compare the two results below, then paint, change the pipeline, or upload your own image.
"""


def build() -> gr.Blocks:
    with gr.Blocks(title="Fraction-guided segmentation demo") as demo:
        gr.Markdown(INTRO)
        with gr.Tabs():
            with gr.Tab("Segment (one image)", elem_id="tab_seg"):
                with gr.Column(elem_id="wrap_seg", elem_classes=["fs-tabwrap"]):
                    seg_load, seg_outs = build_tab("seg")
            with gr.Tab("Transfer (several images)", elem_id="tab_tr"):
                with gr.Column(elem_id="wrap_tr"):
                    build_tab("tr")
        with gr.Accordion("About, data sources and licences", open=False):
            gr.Markdown(ABOUT)
        if seg_load is not None:
            demo.load(seg_load, None, seg_outs, show_progress="hidden")
    return demo


ABOUT = """
**Method.** Features: classical filter bank (interactive_seg_backend, tldr-group, MIT) plus one deep model (SAM ViT-B,
C-RADIOv3-B, or Vulture's upsampled DINOv2 features). A random forest is trained on the scribbled pixels. Fraction
guidance (G1 P-tile, G2 Sinkhorn, G3 graph cut + pull) then chooses labels whose phase fractions match the given
estimate. The code is the code of the fraction-guidance benchmark (Dec 2026), so the numbers here match it.

**Example images** (only for demonstration): UHCS (Hecht et al. 2017), Ni superalloy *Super* (Stuckner et al. 2022)
and both via the WUT-AI4Mat collection (Zenodo 24402746, CC BY 4.0); Ni-WC composite SEM (Zenodo 17315241, CC BY 4.0);
DoITPoMS Micrograph Library, University of Cambridge (CC BY-NC-SA 4.0; scale bars filled in, labels drawn for this
project); MetalDAM (ArcelorMittal & DaSCI, CC BY-NC-ND 4.0; only shown when the private copy is available).
MetalDAM scribbles were simulated from the ground truth; the others were drawn by hand.

**Models** download from their original sources on first use: SAM (Apache-2.0), C-RADIOv3 (NVIDIA Open Model
Licence), Vulture (MIT). Uploaded images are only kept for your session.
"""

def _private_paths() -> list[str]:
    """Folders the browser may load images from: the example folders (public and, if present, private) and the
    temporary folder for uploads and scribbles."""
    roots = {str(Path(e["root"])) for e in ex.catalogue().values()}
    return sorted(roots)


def main():
    # Print each line at once even when output goes to a pipe (Colab's "!python app.py"), so the public link shows up
    sys.stdout.reconfigure(line_buffering=True)
    demo = build()
    pw = os.environ.get("FRACSEG_PASSWORD")
    if ON_ZEROGPU:
        try:
            fx.get_model("sam")       # the default model: load it at start-up, not on the first click
        except Exception as e:
            print("preload failed:", e)
    demo.queue(default_concurrency_limit=4).launch(
        auth=(lambda u, p: p == pw) if pw else None,
        auth_message="This demo is password protected. Any user name; use the password you were sent.",
        share=os.environ.get("FRACSEG_SHARE") == "1",
        allowed_paths=_private_paths() + [str(TMP)],
        head=f"<script>{(ROOT / 'static/fracseg_ui.js').read_text()}</script>", css=CSS,
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
    )


if __name__ == "__main__":
    main()

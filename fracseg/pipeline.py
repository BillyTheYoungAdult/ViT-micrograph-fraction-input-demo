"""Runs the whole pipeline on one image (Segment tab) or many images (Transfer tab).

    results = run(items, settings, deep_features, progress)

items      list of Item: the image, its scribbles (or None), and for examples the ground truth.
deep_features(items, model) -> list of dicts, one per item: the deep model's output for that image (see
           features.deep_raw / features.load_precomputed). It is passed in by the app because it is where the GPU,
           the GPU queue and the CPU fallback are handled; the pipeline itself only uses the CPU.
progress(stage, fraction_done, detail) is called at every step, for the app's progress tracker.

Transfer: the classifier is trained on the scribbles of every scribbled image (one forest for the whole set) and
then labels every chosen image, including those with no scribbles. A phase keeps its class number (and colour)
across images, so phase 2 must mean the same phase in every image you scribble.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np

from . import classify, features as fx, guidance as gd, metrics as mt, smoothing, superpixels as sp
from .settings import Settings, resolve_fractions

G3_MAX_PX = int(os.environ.get("FRACSEG_G3_MAX_PX", "0"))   # >0: pixel-level G3 on a block-averaged grid of <= this


@dataclass
class Item:
    name: str
    img: np.ndarray                         # float32 [0, 1], (H, W) grey or (H, W, 3) colour
    scrib: np.ndarray | None = None         # uint8 (H, W): 0 = none, 1-6 = phase
    truth: np.ndarray | None = None         # uint8 (H, W) ground-truth class ids, 255 = not scored
    use: list = field(default_factory=list)  # GT classes that are scored
    gt_names: list = field(default_factory=list)
    uid: str | None = None                  # example id (DATASET__STEM), None for uploads
    dataset: str | None = None              # example dataset slug

    @property
    def ok(self) -> np.ndarray:
        """Pixels that count (scores, fractions, guidance): everything except ground-truth 255."""
        return self.truth != 255 if self.truth is not None else np.ones(self.img.shape[:2], bool)

    @property
    def scribbled(self) -> bool:
        return self.scrib is not None and bool((self.scrib > 0).any())


def _noop(*a, **k):
    pass


def check(items: list[Item], s: Settings) -> str:
    """Problems that stop a run, as a message for the user ('' = fine)."""
    if not items:
        return "Choose an image first."
    if not any(it.scribbled for it in items):
        return "Paint at least two phases on an image first (no scribbles yet)."
    cls = set()
    for it in items:
        if it.scribbled:
            cls |= set(np.unique(it.scrib).tolist()) - {0}
    if len(cls) < 2:
        return "Scribble at least two different phases."
    if not s.use_true_fractions:
        _, _, err = resolve_fractions(s, sorted(cls))
        if err:
            return err
    return ""


def guided_labels(P, w, wu, edges_fn, target, unc, method, shape=None, grey=None):
    """Labels (indices into the class list) for one guidance method. P (n, k)."""
    if method == "plain" or target is None:
        return gd.plain(P)
    t = np.asarray(target, float)
    if method != "G3":
        return gd.FUN[method](P, w, t)
    band = np.maximum(np.asarray(unc, float), 0.01)        # G3 band = max(uncertainty, 1 pp), as in the benchmark
    if shape is not None and G3_MAX_PX and P.shape[0] > G3_MAX_PX:     # coarse grid for very large images
        H, W = shape
        f = int(np.ceil(np.sqrt(P.shape[0] / G3_MAX_PX)))
        Hc, Wc = -(-H // f), -(-W // f)
        def blk(a, op):
            pad = np.pad(a, ((0, Hc * f - H), (0, Wc * f - W)) + ((0, 0),) * (a.ndim - 2), mode="edge")
            return op(pad.reshape(Hc, f, Wc, f, *a.shape[2:]), axis=(1, 3))
        k = P.shape[1]
        Pc = blk(P.reshape(H, W, k), np.mean).reshape(-1, k)
        wc = blk(w.reshape(H, W).astype(float), np.sum).ravel()
        lab = gd.g3(Pc, wc, t, band, gd.pixel_edges(blk(grey, np.mean)), wu=np.full(len(Pc), float(f * f)))
        return np.repeat(np.repeat(lab.reshape(Hc, Wc), f, 0), f, 1)[:H, :W].ravel()
    return gd.g3(P, w, t, band, edges_fn(), wu=wu)


def run(items: list[Item], s: Settings, deep_features, progress=_noop) -> dict:
    """Run the pipeline. Returns {'classes', 'smap', 'per_image': [...], 'seconds': {...}, 'notes': [...]}."""
    T = {}
    notes = []
    n = len(items)
    t0 = time.perf_counter()

    # ---- 1-2. features --------------------------------------------------------------------------------------
    progress("Extracting features", 0.05, "")
    deep = deep_features(items, s.model) if s.model != "classical" else [None] * n
    pca = None
    if s.model != "classical" and fx.needs_pca(s.model, s.upsampling):
        raw = [d for d in deep if d is not None and not d.get("projected")]
        if raw:
            pca = _shared_pca(items, s.model) or fx.fit_pca([d["grid"] for d in raw])
    T["features"] = time.perf_counter() - t0

    # ---- 3. superpixels (made fresh on each image) ----------------------------------------------------------
    regs = [None] * n
    if s.superpixels != "none":
        t1 = time.perf_counter()
        for i, it in enumerate(items):
            progress("Building superpixels", 0.15 + 0.1 * i / n, f"{i + 1}/{n}")
            if s.superpixels == "sam_kmeans" and i == 0:
                sam = deep if s.model == "sam" else deep_features(items, "sam")
            regs[i] = _superpixels(it, s, sam[i] if s.superpixels == "sam_kmeans" else None)
        T["superpixels"] = time.perf_counter() - t1

    # ---- 4. training data from every scribbled image, one forest ----------------------------------------------
    t1 = time.perf_counter()
    X, y = [], []
    for i, it in enumerate(items):
        if not it.scribbled:
            continue
        progress("Collecting training data", 0.25 + 0.1 * i / n, f"{i + 1}/{n}")
        F = fx.stack(it.img, s.model, deep[i], pca)
        lab = it.scrib.astype(np.int64)
        if regs[i] is None:
            m = lab.ravel() > 0
            X.append(F.reshape(-1, F.shape[-1])[m]); y.append(lab.ravel()[m])
        else:
            yr = sp.region_labels(lab, regs[i])
            R = sp.region_means(F, regs[i])
            X.append(R[yr > 0]); y.append(yr[yr > 0])
        del F
    classes = sorted(set(np.concatenate(y).tolist()))
    progress("Training classifier", 0.4, f"{sum(len(a) for a in y):,} training {'pixels' if regs[0] is None else 'superpixels'}")
    model = classify.fit(np.concatenate(X), np.concatenate(y), s.rf_trees, s.rf_depth)
    del X, y
    T["train"] = time.perf_counter() - t1

    # mapping scribble class -> GT class, pooled over the scribbled images that have a ground truth
    smap = mt.scribble_to_gt([it.scrib for it in items], [it.truth for it in items])
    targets_typed, unc, _ = (None, [0.0] * len(classes), "") if s.use_true_fractions else resolve_fractions(s, classes)
    methods = s.methods()

    # ---- 5-6. per image: predict, smooth, guide, score ----------------------------------------------------------
    per = []
    for i, it in enumerate(items):
        ti = time.perf_counter()
        base = 0.45 + 0.5 * i / n
        step = 0.5 / n
        progress("Predicting", base, f"image {i + 1}/{n}")
        F = fx.stack(it.img, s.model, deep[i], pca)
        H, W = it.img.shape[:2]
        reg = regs[i]
        ok = it.ok
        g = fx.grey(it.img).astype(np.float32)
        if reg is None:
            P = classify.predict(model, F.reshape(-1, F.shape[-1]), classes)
            w, wu = ok.ravel().astype(float), None
            edges_fn = lambda g=g: gd.pixel_edges(g)
        else:
            P = classify.predict(model, sp.region_means(F, reg), classes)
            nr = int(reg.max()) + 1
            w = np.bincount(reg.ravel(), weights=ok.ravel().astype(float), minlength=nr)
            wu = np.bincount(reg.ravel(), minlength=nr).astype(float)
            edges_fn = lambda reg=reg, g=g: gd.region_edges(reg, g)
        del F
        if s.smoothing != "off":
            progress("Smoothing", base + 0.2 * step, f"image {i + 1}/{n}")
            k = len(classes)
            Pimg = P.reshape(H, W, k) if reg is None else P[reg]
            Q = smoothing.apply(Pimg, it.img, s)
            P = Q.reshape(-1, k) if reg is None else sp.region_means(Q, reg)
        # targets for this image
        truth_f = None
        if it.truth is not None and smap:
            truth_f = mt.true_fractions(it.truth, classes, smap)
        target = truth_f if (s.use_true_fractions and truth_f is not None) else targets_typed
        u = unc if not s.use_true_fractions else [0.0] * len(classes)
        out = {}
        to_map = (lambda lab: np.asarray(classes)[lab].reshape(H, W)) if reg is None else \
                 (lambda lab: np.asarray(classes)[lab][reg])
        out["plain"] = to_map(gd.plain(P))
        times = {}
        if target is not None:
            for j, m in enumerate(methods):
                progress("Applying fraction guidance", base + (0.3 + 0.6 * j / len(methods)) * step,
                         f"{m}, image {i + 1}/{n}")
                tg = time.perf_counter()
                lab = guided_labels(P, w, wu, edges_fn, target, u, m, (H, W) if reg is None else None, g)
                times[m] = time.perf_counter() - tg
                out[m] = to_map(lab)
        elif s.use_true_fractions:
            notes.append(f"{it.name}: no ground truth, so no true fractions; only the unguided result is shown.")
        # scores
        rec = dict(name=it.name, uid=it.uid, maps=out, target=None if target is None else list(map(float, target)),
                   true_fractions=None if truth_f is None else list(map(float, truth_f)), scribbled=it.scribbled,
                   seconds_guidance=times, n_regions=None if reg is None else int(reg.max()) + 1)
        rec["fractions"] = {k: list(map(float, mt.fractions(v, classes, ok))) for k, v in out.items()}
        if it.truth is not None and smap:
            ceil = 1.0 if reg is None else mt.region_ceiling(reg, it.truth, it.use)
            rec["scores"] = {k: mt.score(v, it.truth, it.use, smap, ceil) for k, v in out.items()}
        rec["seconds"] = time.perf_counter() - ti
        per.append(rec)
    T["total"] = time.perf_counter() - t0
    progress("Done", 1.0, "")
    return dict(classes=classes, smap=smap, per_image=per, seconds=T, notes=notes, methods=methods)


def _superpixels(it: Item, s: Settings, deep_sam: dict | None) -> np.ndarray:
    if s.superpixels == "slic":
        return sp.slic(it.img, s.slic_region_px, s.slic_compactness)
    # raw SAM tokens, or for the bundled examples the dataset-PCA projection of them (32 numbers per token)
    return sp.sam_kmeans(deep_sam["grid"].astype(np.float32), deep_sam["crop_hw"], it.img.shape[:2], s.kmeans_k)


_PCA_CACHE: dict = {}


def _shared_pca(items: list[Item], model: str) -> dict | None:
    """The benchmark's dataset-wide PCA, if every image is an example of the same dataset."""
    from .examples import pca_file
    ds = {it.dataset for it in items}
    if len(ds) != 1 or None in ds:
        return None
    f = pca_file(model, next(iter(ds)))
    if f is None:
        return None
    if f not in _PCA_CACHE:
        z = np.load(f)
        _PCA_CACHE[f] = dict(mean=z["mean"], comp=z["comp"], scale=float(z["scale"]))
    return _PCA_CACHE[f]

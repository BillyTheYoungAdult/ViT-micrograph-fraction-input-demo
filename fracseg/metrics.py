"""Scores, fractions, colours and error maps.

Definitions (the same as the benchmark):
  IoU of a phase    (pixels both predicted and truly that phase) / (pixels predicted or truly that phase).
  mIoU              mean IoU over the ground-truth phases present in the image. Each scribbled class is paired with
                    the ground-truth phase under most of its scribbles ("direct" mapping).
  chance mIoU       the mIoU of random labels drawn with the true fractions p: mean of p / (2 - p).
  ceiling           the best mIoU any labelling could reach: 1 for pixels; with superpixels, the mIoU when every
                    superpixel takes its majority true phase.
  rmIoU             (mIoU - chance) / (ceiling - chance): 0 = no better than chance, 1 = as good as possible.
                    It makes images with different numbers of phases and different superpixels comparable.
  fraction error    mean over phases of |output fraction - true fraction|, in percentage points (pp).

Pixels with ground truth 255 (scale bars, the void at a sample edge) are left out of every score and fraction.
"""
from __future__ import annotations

import numpy as np

# Class colours (scribbles and prediction overlays): the scribble tool's colours. Index 0 = phase 1.
CLASS_COLOURS = [(230, 25, 75), (60, 180, 75), (67, 99, 216), (255, 225, 25), (245, 130, 49), (145, 30, 180)]
CLASS_HEX = ["#%02x%02x%02x" % c for c in CLASS_COLOURS]
ERR_COLOURS = {"tp": (40, 170, 60), "fn": (220, 40, 40), "fp": (255, 150, 30), "tn": (150, 150, 150),
               "ignored": (40, 40, 40)}


def scribble_to_gt(scribs: list[np.ndarray], truths: list[np.ndarray]) -> dict[int, int]:
    """Scribble class (1-6) -> ground-truth class: the GT class under most of that class's scribbled pixels,
    pooled over every image that has both scribbles and a ground truth. -1 if it only falls on ignored pixels."""
    cnt: dict[int, np.ndarray] = {}
    for s, t in zip(scribs, truths):
        if s is None or t is None:
            continue
        for c in set(np.unique(s).tolist()) - {0}:
            g = t[(s == c) & (t != 255)]
            cnt[c] = cnt.get(c, np.zeros(256, np.int64)) + np.bincount(g, minlength=256)[:256]
    return {c: (int(v[:255].argmax()) if v[:255].sum() else -1) for c, v in cnt.items()}


def chance_miou(truth: np.ndarray, use: list[int]) -> float:
    ok = truth != 255
    cls = sorted(set(np.unique(truth[ok]).tolist()) & set(use))
    p = np.array([np.mean(truth[ok] == c) for c in cls])
    return float(np.mean(p / (2 - p))) if len(p) else np.nan


def region_ceiling(reg: np.ndarray, truth: np.ndarray, use: list[int]) -> float:
    ok = truth != 255
    n = int(reg.max()) + 1
    cnt = np.bincount(reg[ok].astype(np.int64) * 256 + truth[ok], minlength=n * 256).reshape(n, 256)[:, :255]
    return miou_gt(cnt.argmax(1)[reg], truth, use)


def miou_gt(pred_gt: np.ndarray, truth: np.ndarray, use: list[int]) -> float:
    """mIoU of a map already in ground-truth class ids (-1 = unmapped) over the `use` classes present."""
    iou = iou_per_class(pred_gt, truth, use)
    return float(np.mean(list(iou.values()))) if iou else np.nan


def iou_per_class(pred_gt: np.ndarray, truth: np.ndarray, use: list[int]) -> dict[int, float]:
    ok = truth != 255
    n = max(int(truth[ok].max(initial=0)), int(pred_gt.max(initial=0)), max(use, default=0)) + 1
    p = pred_gt[ok].astype(np.int64)
    t = truth[ok].astype(np.int64)
    keep = p >= 0
    C = np.bincount(t[keep] * n + p[keep], minlength=n * n).reshape(n, n)
    # pixels predicted as an unmapped class still count as missed for their true class
    tot_true = np.bincount(t, minlength=n)
    inter = np.diag(C).astype(float)
    union = tot_true + C.sum(0) - np.diag(C)
    return {g: float(inter[g] / max(union[g], 1)) for g in use if tot_true[g] > 0}


def fractions(pred: np.ndarray, classes: list[int], ok: np.ndarray | None = None) -> np.ndarray:
    """Fraction of each class in `classes` (pred holds class ids) over the scored pixels."""
    v = pred[ok] if ok is not None else pred.ravel()
    a = np.array([np.sum(v == c) for c in classes], float)
    return a / max(a.sum(), 1)


def true_fractions(truth: np.ndarray, classes: list[int], smap: dict[int, int]) -> np.ndarray:
    """True fraction of each scribbled class (benchmark rule): its GT class's fraction over scored pixels;
    GT classes nobody scribbled are absorbed proportionally (the result sums to 1)."""
    ok = truth != 255
    gt = np.bincount(truth[ok].ravel(), minlength=256)[:255] / max(ok.sum(), 1)
    tgt = [smap.get(c, -1) for c in classes]
    f = np.array([gt[g] / tgt.count(g) if g >= 0 else 0.0 for g in tgt])
    return f / f.sum() if f.sum() > 0 else np.full(len(classes), 1 / len(classes))


def score(pred: np.ndarray, truth: np.ndarray, use: list[int], smap: dict[int, int], ceiling: float = 1.0) -> dict:
    """pred holds scribble class ids (1-6). Returns mIoU, rmIoU, chance, ceiling and IoU per GT class."""
    lut = np.full(256, -1, np.int64)
    for c, g in smap.items():
        lut[c] = g
    pg = lut[pred]
    iou = iou_per_class(pg, truth, use)
    m = float(np.mean(list(iou.values()))) if iou else np.nan
    ch = chance_miou(truth, use)
    r = (m - ch) / (ceiling - ch) if ceiling > ch else np.nan
    return dict(miou=m, rmiou=r, chance=ch, ceiling=ceiling, iou=iou)


# ---------------------------------------------------------------------------------------------------- pictures
def overlay(img: np.ndarray, lab: np.ndarray, alpha: float = 0.5, colours=None, ignore: np.ndarray | None = None) -> np.ndarray:
    """RGB uint8 picture: the image with each class (1-6; 0 = none) tinted in its colour."""
    base = np.clip(img if img.ndim == 3 else np.repeat(img[..., None], 3, 2), 0, 1) * 255
    lut = np.zeros((256, 3), np.float32)
    for i, c in enumerate(colours or CLASS_COLOURS):
        lut[i + 1] = c
    col = lut[lab.astype(np.int64)]
    a = np.where(lab[..., None] > 0, alpha, 0.0)
    out = base * (1 - a) + col * a
    if ignore is not None:
        out[ignore] = out[ignore] * 0.3
    return out.astype(np.uint8)


def error_map(pred: np.ndarray, truth: np.ndarray, cls: int, gt_cls: int) -> np.ndarray:
    """RGB uint8 map for one phase: green = true positive, red = false negative (missed), orange = false positive,
    grey = true negative, dark = not scored."""
    out = np.zeros(pred.shape + (3,), np.uint8)
    p, t = pred == cls, truth == gt_cls
    for m, k in ((p & t, "tp"), (~p & t, "fn"), (p & ~t, "fp"), (~p & ~t, "tn"), (truth == 255, "ignored")):
        out[m] = ERR_COLOURS[k]
    return out


def gt_as_classes(truth: np.ndarray, smap: dict[int, int]) -> np.ndarray:
    """Ground truth drawn in scribble-class colours (GT classes with no scribble class -> 0, not tinted)."""
    lut = np.zeros(256, np.int64)
    for c, g in smap.items():
        if g >= 0:
            lut[g] = c
    return lut[truth]

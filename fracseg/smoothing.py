"""Step 5 (optional): smoothing.

Smoothing cleans up the classifier's probability maps before any labels are chosen, so the unguided and the guided
result get exactly the same smoothing. It removes speckle, but it also blurs thin or small features.

  gaussian   blurs each phase's probability map with a Gaussian of width sigma (px), then the most likely phase
             is picked as usual.
  majority   each pixel takes the share of each phase among the most-likely labels in a square window of the given
             radius (a soft "majority vote"); picking the largest share is the classic majority (modal) filter.
  densecrf   an edge-aware clean-up (Kraehenbuehl & Koltun 2011, pydensecrf): neighbouring pixels of similar colour
             are pushed to share a label, but labels can change across edges. Spatial sigma (px) and colour sigma
             (grey levels 0-255) set what counts as "near" and "similar"; the weight sets how strong the push is.

Each function takes P (H, W, k) probabilities and returns smoothed probabilities of the same shape.
"""
from __future__ import annotations

import numpy as np


def gaussian(P: np.ndarray, sigma: float) -> np.ndarray:
    from scipy.ndimage import gaussian_filter
    if sigma <= 0:
        return P
    Q = np.stack([gaussian_filter(P[..., j], sigma) for j in range(P.shape[-1])], -1)
    return Q / np.maximum(Q.sum(-1, keepdims=True), 1e-9)


def majority(P: np.ndarray, radius: int) -> np.ndarray:
    from scipy.ndimage import uniform_filter
    if radius <= 0:
        return P
    lab = P.argmax(-1)
    size = 2 * int(radius) + 1
    Q = np.stack([uniform_filter((lab == j).astype(np.float32), size) for j in range(P.shape[-1])], -1)
    return 0.999 * Q / np.maximum(Q.sum(-1, keepdims=True), 1e-9) + 0.001 * P    # P breaks ties


def densecrf(P: np.ndarray, img: np.ndarray, sxy: float, srgb: float, weight: float, iters: int) -> np.ndarray:
    import pydensecrf.densecrf as dcrf
    from pydensecrf.utils import unary_from_softmax
    H, W, k = P.shape
    u8 = (np.clip(img if img.ndim == 3 else np.repeat(img[..., None], 3, 2), 0, 1) * 255).astype(np.uint8)
    d = dcrf.DenseCRF2D(W, H, k)
    d.setUnaryEnergy(np.ascontiguousarray(unary_from_softmax(np.clip(P, 1e-5, 1).transpose(2, 0, 1))))
    d.addPairwiseGaussian(sxy=1, compat=1)                     # tiny pure-smoothness term, as is usual
    d.addPairwiseBilateral(sxy=float(sxy), srgb=float(srgb), rgbim=np.ascontiguousarray(u8), compat=float(weight))
    Q = np.array(d.inference(int(iters)), np.float32).reshape(k, H, W).transpose(1, 2, 0)
    return Q


def apply(P: np.ndarray, img: np.ndarray, s) -> np.ndarray:
    """Smoothing chosen in Settings s (P is (H, W, k)); pixel level only."""
    if s.smoothing == "gaussian":
        return gaussian(P, s.gauss_sigma)
    if s.smoothing == "majority":
        return majority(P, s.majority_radius)
    if s.smoothing == "densecrf":
        return densecrf(P, img, s.crf_sxy, s.crf_srgb, s.crf_weight, s.crf_iters)
    return P

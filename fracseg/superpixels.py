"""Step 3 (optional): superpixels.

Superpixels are small, roughly uniform patches made by over-segmenting the image. With superpixels on, the
features are averaged over each superpixel and the classifier labels whole superpixels instead of single pixels.
This removes pixel noise, but a superpixel that straddles a phase boundary can only take one label, so the best
score any labelling can reach (the "ceiling") drops below 1.

  slic        SLIC (Achanta et al. 2012): k-means in (brightness, x, y) space. Region size = the approximate side
              of one superpixel in px (so its area is about size^2); compactness trades shape regularity against
              following brightness edges.
  sam_kmeans  the benchmark's 'region' maps: k-means (k clusters) on the SAM encoder's pixel features (PCA to 8
              numbers per image), split into connected pieces; pieces under 20 px are merged into a neighbour.
              So the number of superpixels is usually much larger than k (about 2-3 thousand for k = 100-400).
"""
from __future__ import annotations

import numpy as np


def tidy(lab: np.ndarray) -> np.ndarray:
    """Relabel to 0..n-1 with no gaps."""
    _, inv = np.unique(lab, return_inverse=True)
    return inv.reshape(lab.shape).astype(np.int64)


def adjacency(labels: np.ndarray) -> dict[tuple[int, int], int]:
    """Shared-border length (in pixel pairs) between every pair of touching superpixels (4-connectivity)."""
    pairs = []
    n = int(labels.max()) + 1
    for a, b in ((labels[:, :-1], labels[:, 1:]), (labels[:-1, :], labels[1:, :])):
        m = a != b
        lo, hi = np.minimum(a[m], b[m]), np.maximum(a[m], b[m])
        pairs.append(lo.astype(np.int64) * n + hi)
    if not sum(len(p) for p in pairs):
        return {}
    keys, counts = np.unique(np.concatenate(pairs), return_counts=True)
    return {(int(k // n), int(k % n)): int(c) for k, c in zip(keys, counts)}


def merge_small(lab: np.ndarray, min_px: int = 20) -> np.ndarray:
    """Merge pieces smaller than min_px into the neighbour they share most border with."""
    lab = tidy(lab)
    for _ in range(3):
        n = lab.max() + 1
        area = np.bincount(lab.ravel(), minlength=n)
        small = area < min_px
        if not small.any():
            break
        best = {}
        for (a, b), c in adjacency(lab).items():
            for x, y in ((a, b), (b, a)):
                if small[x] and (x not in best or c > best[x][1]) and not small[y]:
                    best[x] = (y, c)
        if not best:
            break
        m = np.arange(n)
        for x, (y, _) in best.items():
            m[x] = y
        lab = tidy(m[lab])
    return lab


def slic(img: np.ndarray, region_px: int, compactness: float) -> np.ndarray:
    from skimage import segmentation
    g = img.mean(2) if img.ndim == 3 else img
    n = max(int(g.size / max(region_px, 2) ** 2), 2)
    lab = segmentation.slic(g.astype(np.float32), n_segments=n, compactness=compactness, sigma=1.0,
                            channel_axis=None, start_label=0, enforce_connectivity=True)
    return tidy(lab)


def sam_pixel_pca8(sam_grid: np.ndarray, crop_hw, shape) -> np.ndarray:
    """Per-image PCA to 8 numbers of the L2-normalised SAM tokens, upsampled to every pixel (benchmark recipe)."""
    from sklearn.decomposition import PCA
    from .features import upsample_grid
    F = sam_grid.astype(np.float32)
    R, C, D = F.shape
    X = F.reshape(-1, D)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    P = PCA(8, random_state=0).fit_transform(X)
    P /= P[:, 0].std() + 1e-9
    return upsample_grid(P.reshape(R, C, 8), crop_hw, shape)


def sam_kmeans(sam_grid: np.ndarray, crop_hw, shape, k: int) -> np.ndarray:
    from skimage.measure import label as cc_label
    from sklearn.cluster import MiniBatchKMeans
    F = sam_pixel_pca8(sam_grid, crop_hw, shape)
    H, W, D = F.shape
    X = F.reshape(-1, D)
    km = MiniBatchKMeans(k, n_init=3, random_state=0, batch_size=4096).fit(X[::7])
    c = km.predict(X).reshape(H, W)
    lab = cc_label(c + 1, connectivity=1, background=0) - 1
    return merge_small(lab)


def region_means(F: np.ndarray, reg: np.ndarray) -> np.ndarray:
    """Mean feature vector of each superpixel."""
    from scipy import sparse
    n = int(reg.max()) + 1
    N = reg.size
    M = sparse.csr_matrix((np.ones(N, np.float32), (reg.ravel(), np.arange(N))), shape=(n, N))
    cnt = np.asarray(M.sum(1)).ravel()
    X = F.reshape(N, -1)
    out = np.zeros((n, X.shape[1]), np.float32)
    for j in range(0, X.shape[1], 16):                 # a few columns at a time keeps memory low
        out[:, j:j + 16] = np.asarray(M @ X[:, j:j + 16].astype(np.float32))
    return out / np.maximum(cnt, 1)[:, None]


def region_labels(scrib: np.ndarray, reg: np.ndarray) -> np.ndarray:
    """Training label of each superpixel = the majority scribble class among its scribbled pixels (0 = none)."""
    n = int(reg.max()) + 1
    m = scrib.ravel() > 0
    cnt = np.bincount(reg.ravel()[m].astype(np.int64) * 256 + scrib.ravel()[m], minlength=n * 256).reshape(n, 256)
    y = cnt.argmax(1)
    y[cnt.sum(1) == 0] = 0
    return y

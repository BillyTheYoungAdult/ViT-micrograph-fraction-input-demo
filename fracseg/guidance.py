"""Step 6: fraction guidance. Copied from the benchmark's guidance.py (12 Dec 2026), unchanged in method.

Input: P (n, k) class probabilities (after any smoothing), w (n,) the area of each node that counts towards the
fractions (pixels: 1, or 0 on pixels left out such as a scale bar; superpixels: their scored pixel count), given (k,)
the target fractions, and for G3 an uncertainty band and the neighbour graph.

  plain    no guidance: each pixel takes its most likely phase.
  G1       P-tile / prior shift: each phase's cost -log P gets an offset lam_j, tuned until the output fractions
           match the target (within 0.5 pp). Ignores the uncertainty.
  G2       Sinkhorn (entropic optimal transport): pixels (mass = area) are shared out to phases (mass = target) at
           cost -log P; each pixel takes its largest share. Ignores the uncertainty.
  G3       graph cut + pull: like G1, but also charges a cost for neighbouring pixels with different labels (more so
           where the brightness step between them is small), solved by alpha-expansion min-cuts (PyMaxflow). Any
           result whose fractions lie inside target +- uncertainty is allowed; among those, the one with the lowest
           energy plus a pull towards the target wins. The only method that uses the uncertainty.

Pixels: G1 and G2 are tuned on a fixed random sample of <= 60 000 pixels and then applied to all pixels.
"""
from __future__ import annotations

import os

import numpy as np

# ---------------------------------------------------------------------------------------------------- G1 core
# (eval_fraction.biased_assign from pipeline v2: the Lagrangian of the size-constrained assignment)
def biased_assign(D, w, lo, hi, iters=300, given=None, pull=0.0):
    """argmin_j D_ij + lam_j with lam tuned so every phase's area share sits in [lo_j, hi_j] (Lagrangian of the
    size-constrained assignment LP). Returns labels and lam."""
    k = D.shape[1]
    lam = np.zeros(k)
    W = w.sum()
    step = np.median(np.abs(D)) + 1e-9
    for t in range(iters):
        lab = np.argmin(D + lam, 1)
        a = np.bincount(lab, weights=w, minlength=k) / W
        over, under = a > hi + 1e-9, a < lo - 1e-9
        if not (over.any() or under.any()):
            break
        lam[over] += step; lam[under] -= step
        step *= 0.93
    if given is not None and pull > 0:
        # soft pull to the middle of the band: minimise  mean distance + pull * sum_j ((a_j - given_j) / halfwidth_j)^2
        # (distances scaled so the mean nearest-centre distance is 1) over the biases, keeping the band
        half = np.maximum((hi - lo) / 2, 1e-3)
        Dn = D / (np.average(D.min(1), weights=w) + 1e-12)
        def J(l):
            lb = np.argmin(D + l, 1)
            a = np.bincount(lb, weights=w, minlength=k) / W
            if ((a > hi + 1e-9) | (a < lo - 1e-9)).any():
                return np.inf, lb
            return float(np.average(Dn[np.arange(len(lb)), lb], weights=w) + pull * (((a - given) / half) ** 2).sum()), lb
        best, lab = J(lam)
        st = np.median(np.abs(D)) * 0.2 + 1e-12
        for _ in range(25):
            improved = False
            for jj in range(k):
                for dlt in (-2, -1, 1, 2):
                    l2 = lam.copy(); l2[jj] += dlt * st
                    v, lb = J(l2)
                    if v < best - 1e-12:
                        best, lab, lam, improved = v, lb, l2, True
            if not improved:
                st *= 0.5
                if st < 1e-6 * (np.median(np.abs(D)) + 1e-12):
                    break
    return lab, lam


P_FLOOR = 1e-3                    # -log P capped at 6.9 nats (RF probabilities are often exactly 0 or 1)
G1_TOL = 0.005                    # 0.5 pp
SAMPLE = 60000
BETA = float(os.environ.get("FB_G3_BETA", "0.5"))     # Potts weight in nats per unit border (not tuned on labels)
PULL = 1.0
G3_ITERS = int(os.environ.get("FB_G3_ITERS", "8"))


def _cost(P):
    return -np.log(np.clip(P, P_FLOOR, 1.0))


def _sample(w, rng_seed=0):
    idx = np.flatnonzero(w > 0)
    if len(idx) > SAMPLE:
        idx = np.sort(np.random.default_rng(rng_seed).choice(idx, SAMPLE, replace=False))
    return idx


def fractions(lab, w, k):
    a = np.bincount(lab, weights=w, minlength=k)[:k]
    return a / max(a.sum(), 1e-12)


def plain(P, **_):
    return P.argmax(1)


def prior_shift(P, w, given, **_):
    """G1. Returns labels and the offsets lam (cost units, nats)."""
    D = _cost(P)
    idx = _sample(w)
    lo, hi = np.clip(given - G1_TOL, 0, 1), np.clip(given + G1_TOL, 0, 1)
    np.random.seed(0)
    _, lam = biased_assign(D[idx], w[idx], lo, hi)
    return np.argmin(D + lam, 1), lam


def g1(P, w, given, **_):
    return prior_shift(P, w, given)[0]


SINKHORN_EPS = 0.1               # nats; kernel = P^(1/eps). eps = 1 (kernel = P) left the fractions 1-2 pp off


def g2(P, w, given, iters=1000, eps=SINKHORN_EPS, **_):
    """Sinkhorn on a sample; labels = argmax_j (log P_ij / eps + log v_j). Kernel P^(1/eps) with P floored at
    1e-3 stays >= 1e-30, so plain (not log-domain) scaling is safe in float64; each row is divided by its maximum
    (absorbed by the row scaling u, so the transport plan is unchanged)."""
    idx = _sample(w)
    L = -_cost(P) / eps
    K = np.exp(L[idx] - L[idx].max(1, keepdims=True))
    a = w[idx] / w[idx].sum()
    g = np.clip(given, 1e-6, None); g = g / g.sum()
    v = np.ones(P.shape[1])
    for _ in range(iters):
        u = a / (K @ v)
        v_new = g / (K.T @ u)
        v_new /= v_new.max()
        if np.max(np.abs(np.log(v_new) - np.log(v))) < 1e-7:
            v = v_new; break
        v = v_new
    return np.argmax(L + np.log(v)[None], 1)


# ---------------------------------------------------------------------------------------------------- G3
def pixel_edges(img_grey: np.ndarray):
    """4-neighbour pixel pairs and Potts weights exp(-(dI / s)^2), s = std of the grey image."""
    H, W = img_grey.shape
    idx = np.arange(H * W).reshape(H, W)
    s = float(img_grey.std()) + 1e-6
    e, wt = [], []
    for a, b, ia, ib in ((img_grey[:, :-1], img_grey[:, 1:], idx[:, :-1], idx[:, 1:]),
                         (img_grey[:-1, :], img_grey[1:, :], idx[:-1, :], idx[1:, :])):
        e.append(np.stack([ia.ravel(), ib.ravel()], 1)); wt.append(np.exp(-((a - b).ravel() / s) ** 2))
    return np.concatenate(e), np.concatenate(wt)


def region_edges(reg: np.ndarray, img_grey: np.ndarray):
    """Touching region pairs, weight = shared border length * exp(-(d mean brightness / s)^2) (the
    eval_fraction.pair_weights formula without its median normalisation, so region and pixel energies are on the
    same scale: one region term = the sum of its pixel terms)."""
    from .superpixels import adjacency
    adj = adjacency(reg)
    n = int(reg.max()) + 1
    if not adj:
        return np.zeros((0, 2), int), np.zeros(0)
    cnt = np.bincount(reg.ravel(), minlength=n)
    b = np.bincount(reg.ravel(), weights=img_grey.ravel(), minlength=n) / np.maximum(cnt, 1)
    e = np.array(list(adj.keys())); L = np.array(list(adj.values()), float)
    s = float(np.std(b)) + 1e-6
    return e, L * np.exp(-((b[e[:, 0]] - b[e[:, 1]]) / s) ** 2)


def _energy(U, e, wt, lab):
    return float(U[np.arange(len(lab)), lab].sum() + (wt * (lab[e[:, 0]] != lab[e[:, 1]])).sum())


def expansion(U, e, wt, lab, sweeps=2):
    """Alpha-expansion for the Potts model (Boykov, Veksler & Zabih 2001), each move an exact min-cut (PyMaxflow).
    Same move as eval_fraction.expansion, vectorised so that a million-pixel graph is practical."""
    import maxflow
    n, k = U.shape
    ar = np.arange(n)
    E = _energy(U, e, wt, lab)
    for _ in range(sweeps):
        changed = False
        for al in range(k):
            lp, lq = lab[e[:, 0]], lab[e[:, 1]]
            A = wt * (lp != lq); B = wt * (lp != al); C = wt * (al != lq)
            E0 = U[ar, lab].copy(); E1 = U[:, al].copy()
            E1 += np.bincount(e[:, 0], weights=C - A, minlength=n)
            E1 -= np.bincount(e[:, 1], weights=C, minlength=n)
            cap = B + C - A                                   # >= 0 for Potts; paid when x_p = 0 and x_q = 1
            m = np.minimum(E0, E1)
            g = maxflow.Graph[float]()
            nodes = g.add_nodes(n)
            g.add_grid_tedges(nodes, E1 - m, E0 - m)          # source cap = cost of x = 1 (take alpha)
            s = cap > 1e-12
            if s.any():
                g.add_edges(e[s, 0], e[s, 1], cap[s], np.zeros(int(s.sum())))
            g.maxflow()
            x = g.get_grid_segments(nodes)                   # True = sink side = take alpha
            new = np.where(x, al, lab)
            En = _energy(U, e, wt, new)
            if En < E - 1e-9:
                lab, E, changed = new, En, True
        if not changed:
            break
    return lab


def g3(P, w, given, band, edges, wu=None, iters=None, **_):
    """G3 graph cut + pull. band = half-width (fraction, e.g. 0.05). wu = area of each node for the unary
    (regions: all pixels of the region; pixels: 1). Returns labels."""
    e, wt = edges
    n, k = P.shape
    wu = np.ones(n) if wu is None else wu
    D = _cost(P)
    U0 = D * wu[:, None]
    wtb = BETA * wt
    _, lam = prior_shift(P, w, given)                      # warm start: the G1 offsets
    lab = np.argmin(D + lam, 1)
    lo, hi = given - band - 1e-9, given + band + 1e-9
    half = np.maximum(band, 1e-3)
    scale = float(np.average(D.min(1), weights=wu)) + 1e-3
    best_in, best_out = (np.inf, None), (np.inf, None)
    step = 1.0
    for _ in range(iters or G3_ITERS):
        lab = expansion(U0 + lam[None] * w[:, None], e, wtb, lab)
        a = fractions(lab, w, k)
        viol = float(np.max(np.maximum(lo - a, 0) + np.maximum(a - hi, 0)))
        if viol <= 0:
            J = _energy(U0, e, wtb, lab) / wu.sum() / scale + PULL * float((((a - given) / half) ** 2).sum())
            if J < best_in[0]:
                best_in = (J, lab.copy())
        elif viol < best_out[0]:
            best_out = (viol, lab.copy())
        if np.max(np.abs(a - given)) < G1_TOL:
            break
        lam = lam + step * (a - given) / (given + 0.02)    # too much of class j -> class j costs more
        step *= 0.8
    return best_in[1] if best_in[1] is not None else best_out[1]


FUN = {"plain": plain, "G1": g1, "G2": g2, "G3": g3}

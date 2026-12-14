"""Step 4: the classifier.

A random forest (scikit-learn) is trained on the scribbled pixels (or superpixels) only, then gives every pixel a
probability for each scribbled phase. Training follows interactive_seg_backend's own path, as in the benchmark:
the training rows are shuffled, classes are weighted by 1 / (number of scribbled pixels) ('balanced'), and numpy's
global random seed is fixed so a run can be repeated exactly.

  rf_trees  number of trees. More = smoother probabilities, slower.
  rf_depth  maximum depth of each tree (0 = unlimited). Shallower = less over-fitting to the scribbles, faster.
            The benchmark used scikit-learn's defaults (100 trees, unlimited depth); the demo's default is 200 / 10.
"""
from __future__ import annotations

import numpy as np

PREDICT_CHUNK = 200_000


def fit(X: np.ndarray, y: np.ndarray, trees: int, depth: int, seed: int = 0):
    from interactive_seg_backend.core import shuffle_sample_training_data
    from sklearn.ensemble import RandomForestClassifier
    np.random.seed(seed)          # the forest has no random_state of its own: it draws from numpy's global state
    X, y = shuffle_sample_training_data(X, y, True, -1)
    m = RandomForestClassifier(n_estimators=int(trees), max_depth=int(depth) or None, class_weight="balanced",
                               n_jobs=-1)
    return m.fit(X.astype(np.float32), y)


def predict(model, X: np.ndarray, classes: list[int]) -> np.ndarray:
    """(n, len(classes)) probabilities, columns in the order of `classes` (a class the forest never saw gets 0)."""
    P = np.zeros((len(X), len(classes)), np.float32)
    col = {c: i for i, c in enumerate(classes)}
    seen = [col[int(c)] for c in model.classes_]
    for s in range(0, len(X), PREDICT_CHUNK):
        P[s:s + PREDICT_CHUNK, seen] = model.predict_proba(X[s:s + PREDICT_CHUNK].astype(np.float32))
    return P

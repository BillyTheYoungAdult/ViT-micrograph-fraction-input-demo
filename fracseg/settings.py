"""Run settings: every option in the app's pipeline menu, with its default.

One Settings object fully describes a run, so it is also what the export writes as JSON (settings.json) to make a
run reproducible. Defaults (Joe, 14 Dec 2026): SAM encoder, no superpixels, random forest 200 trees / depth 10,
no smoothing, graph cut + pull (G3) guidance, compared against the unguided result.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

# ---------------------------------------------------------------------------------------------------- choices
# Feature models. Every model is used together with the classical filter bank ("hybrid" features, the Vulture
# recipe used in the benchmark), except "classical", which is the filter bank alone.
MODELS = {
    "sam": "SAM encoder (ViT-B) + classical  [benchmark P4]",
    "radio": "C-RADIOv3-B + classical  [P6]",
    "vulture_featup": "Vulture default (FeatUp-trained upsampler, DINOv2-S) + classical  [P2]",
    "vulture_alibi": "Vulture ALiBi (compressed ALiBi DINOv2-S) + classical  [P3]",
    "classical": "Classical filters only (Weka-style filter bank)  [P1]",
}
GPU_MODELS = {"sam", "radio", "vulture_featup", "vulture_alibi"}       # the ones that benefit from a GPU
UPSAMPLING = {"vulture": "Vulture learned upsampler", "bilinear": "Bilinear"}
SUPERPIXELS = {"none": "None (classify every pixel)", "slic": "SLIC", "sam_kmeans": "SAM-encoder k-means"}
SMOOTHING = {"off": "Off", "gaussian": "Gaussian", "majority": "Majority filter", "densecrf": "DenseCRF"}
GUIDANCE = {"G1": "P-tile / prior shift (G1)", "G2": "Sinkhorn (G2)", "G3": "Graph cut + pull (G3)"}
COMPARE = {"selected": "Unguided vs selected method", "all": "Unguided vs all three methods", "off": "Off"}
N_CLASSES_MAX = 6


@dataclass
class Settings:
    # 1-2. features
    model: str = "sam"
    upsampling: str = "bilinear"           # "vulture" is only possible (and the default) for the two Vulture models
    # 3. superpixels
    superpixels: str = "none"
    slic_region_px: int = 15               # SLIC: approximate side length of one superpixel, in pixels
    slic_compactness: float = 0.1          # SLIC: higher = squarer superpixels, lower = follow edges more
    kmeans_k: int = 200                    # SAM-encoder k-means: number of clusters (then split into connected pieces)
    # 4. classifier
    rf_trees: int = 200
    rf_depth: int = 10                     # 0 = unlimited (the benchmark used sklearn's defaults: 100 trees, unlimited)
    # 5. smoothing (applied to the class probabilities, before guidance; the same for guided and unguided)
    smoothing: str = "off"
    gauss_sigma: float = 2.0               # px
    majority_radius: int = 3               # px
    crf_sxy: float = 3.0                   # DenseCRF spatial sigma (px)
    crf_srgb: float = 13.0                 # DenseCRF colour sigma (0-255 grey levels)
    crf_weight: float = 10.0               # DenseCRF strength of the edge-aware term
    crf_iters: int = 5
    # 6. fraction guidance
    guidance: str = "G3"
    compare: str = "selected"
    # 6a. phase fractions, one entry per class 1-6: percent (or None = not given), +- uncertainty (pp), balance tick
    fractions: list = field(default_factory=lambda: [None] * N_CLASSES_MAX)
    uncertainty: list = field(default_factory=lambda: [0.0] * N_CLASSES_MAX)
    balance: list = field(default_factory=lambda: [False] * N_CLASSES_MAX)
    use_true_fractions: bool = False       # examples only: take each image's true fractions from its ground truth

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, s: str) -> "Settings":
        return cls(**json.loads(s))

    def methods(self) -> list[str]:
        """Guided methods to run, given the 'compare' choice."""
        if self.guidance == "off" or self.compare == "off":
            return []
        return ["G1", "G2", "G3"] if self.compare == "all" else [self.guidance]

    def cache_key_features(self) -> tuple:
        return (self.model, self.upsampling)


def default_upsampling(model: str) -> str:
    return "vulture" if model.startswith("vulture") else "bilinear"


def resolve_fractions(s: Settings, classes: list[int]) -> tuple[list[float] | None, list[float], str]:
    """Turn the typed fraction boxes into target fractions for the scribbled classes.

    Returns (targets in [0, 1] for each class in `classes`, or None if no fraction was typed;
    uncertainty in [0, 1] per class; an error message or '').

    Rule (spec): either the typed phases add up to 100 %, or exactly one phase is ticked 'balance' and takes
    100 % minus the rest. A class with no scribbles cannot be guided, so it must not be given a fraction.
    """
    typed = {c: s.fractions[c - 1] for c in range(1, N_CLASSES_MAX + 1) if s.fractions[c - 1] not in (None, "")}
    bal = [c for c in range(1, N_CLASSES_MAX + 1) if s.balance[c - 1]]
    unc = [float(s.uncertainty[c - 1] or 0) / 100 for c in classes]
    if not typed and not bal:
        return None, unc, ""
    if len(bal) > 1:
        return None, unc, "Only one phase can be the 'balance' phase."
    extra = [c for c in list(typed) + bal if c not in classes]
    if extra:
        return None, unc, f"Phase {extra[0]} has a fraction but no scribbles. Scribble it or clear its fraction."
    for c, v in typed.items():
        if not (0 <= float(v) <= 100):
            return None, unc, f"Phase {c}: fractions must be between 0 and 100 %."
    t = {c: float(v) for c, v in typed.items() if c not in bal}
    if bal:
        rest = 100 - sum(t.values())
        if rest < 0:
            return None, unc, f"The typed fractions add up to {sum(t.values()):.1f} %, so nothing is left for the balance phase."
        t[bal[0]] = rest
    missing = [c for c in classes if c not in t]
    if missing:
        return None, unc, (f"Phase {missing[0]} is scribbled but has no fraction. Give every scribbled phase a "
                           "fraction, or tick one phase as 'balance'.")
    tot = sum(t.values())
    if abs(tot - 100) > 0.5:
        return None, unc, f"The fractions add up to {tot:.1f} %, not 100 %. Fix them or tick one phase as 'balance'."
    return [t[c] / 100 for c in classes], unc, ""

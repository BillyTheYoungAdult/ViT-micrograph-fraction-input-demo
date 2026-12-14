"""fracseg: few-shot segmentation of micrographs with phase-fraction guidance.

The package is the engine behind the demo app (app.py). It is a cleaned-up copy of the code used in the
fraction-guidance benchmark (Dec 2026), so the demo and the benchmark give the same numbers.

How one run goes (each step is its own module, in the order it runs):

    features.py      1-2. features for every pixel (classical filters + an optional deep model, upsampled)
    superpixels.py   3.   optional superpixels (SLIC or SAM-encoder k-means); the classifier then labels whole patches
    classify.py      4.   random forest trained on the scribbled pixels -> probability of each phase per pixel
    smoothing.py     5.   optional clean-up of the probabilities (Gaussian, majority filter, DenseCRF)
    guidance.py      6.   fraction guidance: labels that match the expected phase fractions (G1, G2, G3)
    metrics.py            mIoU, rmIoU, fractions, error maps (when a ground truth exists)
    pipeline.py           runs the steps above for one or many images and reports progress
    examples.py           the bundled example micrographs (images, scribbles, ground truth, true fractions)
    export.py             PNG / CSV / JSON / zip export
"""

__version__ = "1.0.0"

---
title: Fraction-guided segmentation
emoji: 🔬
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Few-shot micrograph segmentation guided by phase fractions
---

# Fraction-guided few-shot segmentation of micrographs

Paint a few strokes per phase on a micrograph, and a random forest on deep features segments the whole image.
If you also know roughly how much of each phase there is (a point count, a phase diagram, a previous
measurement), **fraction guidance** makes the segmentation match those fractions. In a benchmark on 41
micrographs from five datasets, this raised rmIoU by about +0.1 at the median when the fraction estimate was within
about 5 percentage points, and it still helped a little at 10 points off.

This repository is the demo app. It runs in three ways, all from the same code:

| | how | needs |
|---|---|---|
| Hugging Face Space | open the link (password protected) | nothing |
| Google Colab | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillyTheYoungAdult/ViT-micrograph-fraction-input-demo/blob/main/colab/demo.ipynb) | a Google account |
| your computer | `pip install -r requirements.txt && python app.py` | Python 3.12, ~4 GB RAM |

## What you can do

- **Segment tab** (one image): choose an example (sorted by the gain from fraction guidance, best first) or upload
  your own, paint scribbles, pick the pipeline, optionally type the phase fractions, and press **Run**. The result
  is shown without and with fraction guidance side by side, scored by mIoU or rmIoU when a ground truth exists,
  with per-phase error maps.
- **Transfer tab** (several images): scribble on some of them; one classifier is trained on all the scribbles and
  labels every chosen image, including those you did not scribble on.
- **Export**: overlays, label masks, error maps, a side-by-side figure, the metrics as CSV and the settings as JSON.

## The pipeline (steps in the order they run)

| step | options | default |
|---|---|---|
| 1. features | SAM ViT-B encoder, C-RADIOv3-B, Vulture (FeatUp-trained or ALiBi DINOv2-S), each + classical filters; or classical filters only | SAM + classical |
| 2. upsampling | Vulture learned upsampler (Vulture models only) or bilinear | bilinear (Vulture: learned) |
| 3. superpixels | none, SLIC (region size, compactness), SAM-encoder k-means (k) | none |
| 4. classifier | random forest (trees, max depth) | 200 trees, depth 10 |
| 5. smoothing | off, Gaussian (sigma), majority filter (radius), DenseCRF (spatial / colour sigma, weight, iterations) | off |
| 6. fraction guidance | G1 P-tile / prior shift, G2 Sinkhorn, G3 graph cut + pull; per phase a %, a ± uncertainty and a "balance" tick | G3 |
| 7. compare | unguided vs the selected method, or vs all three | selected |

The code in `fracseg/` is the code of the fraction-guidance benchmark (Dec 2026), copied rather than rewritten.
`tests/match_benchmark.py` checks that it reproduces the benchmark's scores (all 41 images, within 0.01 rmIoU).
Note that the benchmark used scikit-learn's default forest (100 trees, unlimited depth); the app's default is
200 trees, depth 10, so the app's numbers for the examples differ slightly from the benchmark's.

## Code map

```
app.py                Gradio interface (both tabs); the only GPU function is gpu_deep()
fracseg/
  settings.py         every option, with defaults; the fraction rule (sum to 100 % or one 'balance' phase)
  features.py         classical, SAM, RADIO, Vulture features; PCA; bilinear upsampling; caches
  superpixels.py      SLIC and SAM-encoder k-means superpixels
  classify.py         random forest
  smoothing.py        Gaussian, majority filter, DenseCRF
  guidance.py         G1 P-tile, G2 Sinkhorn, G3 graph cut + pull (from the benchmark)
  metrics.py          mIoU, rmIoU, fractions, overlays, error maps
  pipeline.py         one run over one or many images, with progress reports
  runner.py           builds the inputs; gets deep features (shipped, cached or computed)
  examples.py         the example set; private examples from a Hugging Face dataset
  export.py           PNG / CSV / JSON / zip
static/fracseg_ui.js  the scribble canvas and paint menu (from the scribble tool v1)
examples/             example micrographs (PNG), scribbles, ground truth, token grids, precomputed results
tools/                build_examples.py and precompute.py (how examples/ was made)
tests/                match_benchmark.py, smoke_test.py
colab/demo.ipynb      runs the app in Colab with a temporary public link
```

## Settings for running it yourself

| variable | effect |
|---|---|
| `FRACSEG_PASSWORD` | ask for this password (any user name) |
| `FRACSEG_SHARE=1` | also open a temporary public `gradio.live` link |
| `HF_TOKEN`, `FRACSEG_PRIVATE_EXAMPLES` | read the MetalDAM examples from a private Hugging Face dataset |
| `FRACSEG_GPU_WAIT` | seconds to wait for a ZeroGPU GPU before falling back to classical features (default 45) |

## Data and licences

The code is MIT-licensed. The example images keep their own licences and are included only to demonstrate the
method:

- **UHCS** (ultrahigh carbon steel SEM; Hecht et al. 2017) and **Super** (Ni superalloy SEM; Stuckner et al. 2022),
  both from the WUT-AI4Mat segmentation collection, Zenodo record 24402746, CC BY 4.0.
- **Ni-WC** (additively manufactured Ni-WC composite SEM), Zenodo record 17315241, CC BY 4.0. The four full images
  were rebuilt from the record's flipped crops.
- **DoITPoMS** Micrograph Library, University of Cambridge, CC BY-NC-SA 4.0. Scale bars were filled in, and the
  phase labels were drawn for this project; these derived files are shared under the same licence.
- **MetalDAM** (ArcelorMittal and DaSCI), CC BY-NC-ND 4.0. Because that licence does not allow sharing modified
  copies, these examples are **not** in this repository; the Space reads them from a private dataset. Their
  scribbles were simulated from the ground truth.

UHCS image B_micrograph1005: its "denuded zone" pixels are scored as spheroidite matrix (as in the benchmark).

Models are downloaded from their original sources on first use: SAM ViT-B (Meta, Apache-2.0), C-RADIOv3-B (NVIDIA
Open Model Licence), Vulture checkpoints and the interactive-seg-backend filters (tldr-group, MIT).

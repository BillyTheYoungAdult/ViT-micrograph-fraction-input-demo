"""Steps 1-2 of the pipeline: a feature vector for every pixel.

Every pipeline uses the classical filter bank, and all but 'classical' add the features of one deep model
(the "hybrid" recipe of Vulture, as in the benchmark):

  classical        interactive_seg_backend's featurise() with its default FeatureConfig (Weka-style filters:
                   Gaussian blur, Sobel edges, Hessian, difference of Gaussians, membrane projections, at sigma
                   1-16 px). Colour images are filtered per channel. Runs on the CPU.
  sam              SAM ViT-B image encoder (facebook/sam-vit-base). The image is resized to 1024 x 1024, giving a
                   64 x 64 grid of 256-number tokens (the "neck" output SAM's mask decoder uses).
  radio            NVIDIA C-RADIOv3-B. The image is cropped to a multiple of 16 px; one 768-number token per 16 px.
  vulture_featup   Vulture's default upsampler (FeatUp-trained) on FiT3D DINOv2-S features, PCA to 32 numbers per
                   image, upsampled to full resolution by Vulture's learned upsampler.
  vulture_alibi    Vulture's ALiBi DINOv2-S, compressed to 24 numbers by a fixed autoencoder, then upsampled.

Deep token grids (SAM, RADIO) are reduced to 32 numbers per token with a PCA (fitted without labels) and then
spread over every pixel by bilinear upsampling. For the bundled examples the PCA is the one fitted on the whole
dataset in the benchmark, and the projected token grids ship with the examples, so the examples never need a GPU.

The deep models download from their original source the first time they are chosen (no weights in this repo).
"""
from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

N_PCA = 32
VULTURE_REPO = "rmdocherty/vulture"          # Vulture checkpoints on Hugging Face (MIT licence)
VULTURE_FILES = {"featup": "fit_reg_f32.pth", "alibi": "alibi_f24.pth",
                 "alibi_ae": "dac_alibi_dv2_e500_c24.pth", "alibi_dino": "alibi_dv2_vits14_reg.pth"}
ALIBI_TILE_ABOVE_PX = 1_200_000              # big images: ALiBi in 2 x 2 overlapping tiles (keeps memory low)
ALIBI_TILE_OVERLAP = 64

_models: dict = {}
_lock = threading.Lock()


def image_key(img: np.ndarray) -> str:
    """Short hash of an image's pixels: the key for every cache (same pixels = same features)."""
    return hashlib.sha1(np.ascontiguousarray(img).tobytes()).hexdigest()[:16] + f"_{img.shape}"


def as_u8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def rgb3(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 3 else np.repeat(img[..., None], 3, 2)


def grey(img: np.ndarray) -> np.ndarray:
    return img.mean(2) if img.ndim == 3 else img


def device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------------------------------- classical
def classical(img: np.ndarray) -> np.ndarray:
    """(H, W, C) float16 classical filter-bank features, exactly as in the benchmark (default FeatureConfig)."""
    import logging
    from interactive_seg_backend.configs import FeatureConfig, TrainingConfig
    from interactive_seg_backend.main import featurise
    logging.getLogger("interactive_seg_backend.utils").setLevel(logging.WARNING)   # it logs every call otherwise
    cfg = TrainingConfig(feature_config=FeatureConfig())
    return np.asarray(featurise(as_u8(img), cfg), np.float16)


# ---------------------------------------------------------------------------------------------------- deep models
class Sam:
    """SAM ViT-B image encoder. extract(img) -> (64, 64, 256) final-layer token grid, crop_hw = image size."""
    repo = "facebook/sam-vit-base"

    def __init__(self):
        from transformers import SamModel, SamProcessor
        self.m = SamModel.from_pretrained(self.repo).vision_encoder.eval().float()
        ip = SamProcessor.from_pretrained(self.repo).image_processor
        self.mean, self.std = tuple(ip.image_mean), tuple(ip.image_std)

    def extract(self, img: np.ndarray, dev: str) -> tuple[np.ndarray, tuple]:
        import torch
        import torch.nn.functional as TF
        self.m.to(dev)
        x = torch.from_numpy(np.ascontiguousarray(rgb3(img).transpose(2, 0, 1), np.float32))[None].to(dev)
        x = TF.interpolate(x, size=(1024, 1024), mode="bilinear", antialias=True, align_corners=False)
        mean = torch.tensor(self.mean, device=dev).view(1, 3, 1, 1)
        std = torch.tensor(self.std, device=dev).view(1, 3, 1, 1)
        with torch.no_grad():
            out = self.m(pixel_values=(x.clamp(0, 1) - mean) / std)
        grid = out.last_hidden_state[0].permute(1, 2, 0).float().cpu().numpy()
        return grid, img.shape[:2]


class Radio:
    """C-RADIOv3-B. extract(img) -> (H/16, W/16, 768) token grid of the image cropped to a multiple of 16 px."""
    repo = "nvidia/C-RADIOv3-B"

    def __init__(self):
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained(self.repo, trust_remote_code=True).eval().float()
        self.rm = self.m.radio_model
        self.p = max(int(self.rm.patch_size), int(self.rm.min_resolution_step))

    def extract(self, img: np.ndarray, dev: str) -> tuple[np.ndarray, tuple]:
        import torch
        self.m.to(dev)
        H, W = (img.shape[0] // self.p) * self.p, (img.shape[1] // self.p) * self.p
        x = torch.from_numpy(np.ascontiguousarray(rgb3(img)[:H, :W].transpose(2, 0, 1), np.float32))[None].to(dev)
        with torch.no_grad():
            final, _ = self.rm.forward_intermediates(x, indices=[0], norm=False, output_fmt="NLC",
                                                     intermediates_only=False)
        t = final.features[0].float().cpu().numpy()
        return t.reshape(H // self.p, W // self.p, -1), (H, W)


def _patch_alibi_block():
    """Newer timm passes block keyword arguments (attn_layer, is_causal) that Vulture's ALiBi block, written for an
    older timm, does not accept. Drop the unknown ones at call time (the same patch the benchmark used)."""
    import inspect
    from vulture.models.external import alibi_vit_wrapper as aw
    if getattr(aw.AlibiBlock.__init__, "_fb_patched", False):
        return
    orig = aw.AlibiBlock.__init__
    ok = set(inspect.signature(orig).parameters)

    def init(self, *args, **kw):
        return orig(self, *args, **{k: v for k, v in kw.items() if k in ok})
    init._fb_patched = True
    aw.AlibiBlock.__init__ = init
    fwd = aw.AlibiAttention.forward
    fok = set(inspect.signature(fwd).parameters)

    def forward(self, x, *args, **kw):
        return fwd(self, x, *args, **{k: v for k, v in kw.items() if k in fok})
    aw.AlibiAttention.forward = forward


class Vulture:
    """Vulture (tldr-group, MIT). extract(img, upsample=True) -> full-resolution (H, W, 32 or 24) features from the
    learned upsampler; upsample=False -> the low-resolution features (one per 14 px), to be upsampled bilinearly."""

    def __init__(self, mode: str):
        from huggingface_hub import hf_hub_download
        from vulture import CompleteUpsampler
        get = lambda k: hf_hub_download(VULTURE_REPO, VULTURE_FILES[k])
        if mode == "vulture_featup":
            self.up = CompleteUpsampler("FEATUP", get("featup"), device="cpu", to_half=False, to_eval=True,
                                        add_flash_attn=False)
        else:
            _patch_alibi_block()
            self.up = CompleteUpsampler("ALIBI_COMPRESSED", get("alibi"), autoencoder_chk_or_cfg=get("alibi_ae"),
                                        dino_chk=get("alibi_dino"), device="cpu", to_half=False, to_eval=True,
                                        add_flash_attn=False)
        self.mode = mode

    def _set_device(self, dev):
        self.up.to(dev)
        self.up.device = dev

    def extract(self, img: np.ndarray, dev: str, upsample: bool = True) -> tuple[np.ndarray, tuple]:
        self._set_device(dev)
        H, W = img.shape[:2]
        if upsample and self.mode == "vulture_alibi" and H * W > ALIBI_TILE_ABOVE_PX:
            return self._tiled(img, dev), (H, W)
        return self._one(img, dev, upsample), (H, W)

    def _one(self, img, dev, upsample):
        import torch
        u8 = as_u8(rgb3(img))
        nb = 4 if dev == "cpu" else 16
        with torch.no_grad():
            if upsample:
                hr = (self.up.forward(u8, n_batch=nb) if self.mode == "vulture_featup" else self.up.forward(u8))
                F = hr[0].float().permute(1, 2, 0).cpu().numpy()
                H, W = u8.shape[:2]
                return F[:H, :W] if F.shape[0] >= H and F.shape[1] >= W else upsample_grid(F, F.shape[:2], (H, W))
            lr_in, _ = self.up.transform_image(u8)
            kw = dict(n_batch=nb) if self.mode == "vulture_featup" else {}
            lr = self.up.get_lr_feats(lr_in, True, False, **kw)
            return lr[0].float().permute(1, 2, 0).cpu().numpy()

    def _tiled(self, img, dev):
        """2 x 2 overlapping tiles at full resolution; each tile keeps its centre part (benchmark recipe)."""
        H, W = img.shape[:2]
        o = ALIBI_TILE_OVERLAP
        ys = [(0, H // 2 + o, 0, H // 2), (H // 2 - o, H, H // 2, H)]
        xs = [(0, W // 2 + o, 0, W // 2), (W // 2 - o, W, W // 2, W)]
        out = None
        for y0, y1, ky0, ky1 in ys:
            for x0, x1, kx0, kx1 in xs:
                F = self._one(img[y0:y1, x0:x1], dev, True)
                if out is None:
                    out = np.zeros((H, W, F.shape[-1]), np.float16)
                out[ky0:ky1, kx0:kx1] = F[ky0 - y0:ky1 - y0, kx0 - x0:kx1 - x0]
        return out


def get_model(name: str):
    """Load a deep model once (on the CPU) and keep it. First use downloads the weights."""
    with _lock:
        if name not in _models:
            _models[name] = Sam() if name == "sam" else Radio() if name == "radio" else Vulture(name)
        return _models[name]


def unload():
    """Forget loaded models and caches (frees memory; the next use reloads from disk)."""
    import gc
    with _lock:
        _models.clear()
    RAW_CACHE.d.clear(); STACK_CACHE.d.clear()
    gc.collect()


def deep_raw(name: str, img: np.ndarray, upsampling: str, dev: str) -> dict:
    """Run one deep model on one image. Returns {'grid': array, 'crop_hw': (h, w), 'full': bool}.
    full = True when the array is already one vector per pixel (Vulture's learned upsampler)."""
    m = get_model(name)
    if name.startswith("vulture"):
        up = upsampling == "vulture"
        g, hw = m.extract(img, dev, upsample=up)
        if not up:   # Vulture's low-res grid covers the image cropped to a multiple of 14 px
            hw = ((img.shape[0] // 14) * 14, (img.shape[1] // 14) * 14)
        return dict(grid=g.astype(np.float16), crop_hw=hw, full=up)
    g, hw = m.extract(img, dev)
    return dict(grid=g.astype(np.float16), crop_hw=hw, full=False)


# ---------------------------------------------------------------------------------------------------- PCA + upsampling
def _unit(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def fit_pca(grids: list[np.ndarray], n: int = N_PCA) -> dict:
    """PCA of L2-normalised tokens pooled over the given images (<= 4000 tokens each), as in the benchmark.
    Scaled so the first component has unit spread."""
    from sklearn.decomposition import PCA
    rng = np.random.default_rng(0)
    X = []
    for g in grids:
        T = _unit(g.reshape(-1, g.shape[-1]).astype(np.float32))
        X.append(T[rng.choice(len(T), min(4000, len(T)), replace=False)])
    X = np.concatenate(X)
    p = PCA(min(n, X.shape[1], len(X)), random_state=0).fit(X)
    scale = float(p.transform(X)[:, 0].std() + 1e-9)
    return dict(mean=p.mean_.astype(np.float32), comp=p.components_.astype(np.float32), scale=scale)


def project(grid: np.ndarray, pca: dict) -> np.ndarray:
    R, C, D = grid.shape
    X = _unit(grid.reshape(-1, D).astype(np.float32))
    return ((X - pca["mean"]) @ pca["comp"].T / pca["scale"]).reshape(R, C, -1).astype(np.float32)


def upsample_grid(grid: np.ndarray, crop_hw, full_hw) -> np.ndarray:
    """Bilinear upsampling of a token grid to the crop it covers, then edge padding to the full image
    (identical to the benchmark's eval_features.upsample)."""
    import torch
    import torch.nn.functional as TF
    h, w = int(crop_hw[0]), int(crop_hw[1])
    t = torch.from_numpy(np.ascontiguousarray(grid, np.float32)).permute(2, 0, 1)[None]
    up = TF.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).numpy()
    H, W = full_hw
    return np.pad(up, ((0, H - h), (0, W - w), (0, 0)), mode="edge")


# ---------------------------------------------------------------------------------------------------- caches
class ByteLRU:
    """A dict that forgets the least recently used entries once their arrays exceed max_bytes."""

    def __init__(self, max_bytes: int):
        self.d: OrderedDict = OrderedDict()
        self.max = max_bytes
        self.lock = threading.Lock()

    @staticmethod
    def _size(v):
        if isinstance(v, np.ndarray):
            return v.nbytes
        if isinstance(v, dict):
            return sum(x.nbytes for x in v.values() if isinstance(x, np.ndarray))
        return 0

    def get(self, k):
        with self.lock:
            if k in self.d:
                self.d.move_to_end(k)
                return self.d[k]
        return None

    def put(self, k, v):
        with self.lock:
            self.d[k] = v
            self.d.move_to_end(k)
            while sum(self._size(x) for x in self.d.values()) > self.max and len(self.d) > 1:
                self.d.popitem(last=False)


RAW_CACHE = ByteLRU(600 * 2**20)        # deep-model outputs, per (model, upsampling, image)
STACK_CACHE = ByteLRU(900 * 2**20)      # full (H, W, C) float16 feature stacks, per (model, upsampling, image)


def stack(img: np.ndarray, model: str, deep: dict | None, pca: dict | None) -> np.ndarray:
    """(H, W, C) float16 features for one image: classical + the deep model's features at every pixel.
    deep = deep_raw() output (or a precomputed, already projected grid with 'projected': True).
    Kept in float16 (half the memory); the classifier converts small chunks to float32 as it goes."""
    key = (model, image_key(img), id(pca) if pca is not None else 0, bool(deep and deep.get("projected")))
    hit = STACK_CACHE.get(key)
    if hit is not None:
        return hit
    C = classical(img)
    if model == "classical":
        out = C
    else:
        g = deep["grid"]
        if deep.get("full"):
            D = g[: img.shape[0], : img.shape[1]].astype(np.float16)
        else:
            # already projected (shipped tokens), or a model that needs no PCA (Vulture's compressed grid)
            P = g.astype(np.float32) if (deep.get("projected") or pca is None) else project(g, pca)
            D = upsample_grid(P, deep["crop_hw"], img.shape[:2]).astype(np.float16)
        out = np.empty(C.shape[:2] + (C.shape[2] + D.shape[2],), np.float16)
        out[..., :C.shape[2]] = C
        out[..., C.shape[2]:] = D
        del C, D
    STACK_CACHE.put(key, out)
    return out


def needs_pca(model: str, upsampling: str) -> bool:
    """SAM and RADIO token grids are reduced by PCA; Vulture's outputs are already 32 / 24 numbers."""
    return model in ("sam", "radio")


def load_precomputed(model: str, uid: str, root: Path) -> dict | None:
    """Projected token grid shipped with an example (examples/tokens/<model>/<uid>.npz), if there is one."""
    f = Path(root) / "tokens" / model / f"{uid}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return dict(grid=z["grid"], crop_hw=tuple(z["crop_hw"]), full=False, projected=True)

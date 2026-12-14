"""Glue between the app (or a script) and the pipeline: building Items and getting deep features.

get_deep(items, model, upsampling, gpu_fn) returns, for each item, the deep model's output:
  1. an example with a shipped, already projected token grid (SAM, RADIO)          -> no compute at all
  2. otherwise the in-memory cache (same image + model already computed)            -> no compute
  3. otherwise gpu_fn(model, upsampling, images) computes it (on the GPU when there is one, else the CPU).
"""
from __future__ import annotations

import numpy as np

from . import examples as ex
from . import features as fx
from .pipeline import Item


def example_item(uid: str, scrib: np.ndarray | None = None) -> Item:
    e = ex.catalogue()[uid]
    img, s, t = ex.load(uid)
    return Item(name=f"{e['dataset_name']} {e['image']}", img=img, scrib=s if scrib is None else scrib, truth=t,
                use=list(range(e["n_phases"])), gt_names=e["phases"], uid=uid, dataset=e["dataset"])


def cpu_deep(model: str, upsampling: str, imgs: list[np.ndarray]) -> list[dict]:
    dev = fx.device()
    return [fx.deep_raw(model, im, upsampling, dev) for im in imgs]


def get_deep(items: list[Item], model: str, upsampling: str, gpu_fn=cpu_deep) -> list[dict]:
    out: list = [None] * len(items)
    todo = []
    # a shipped projected grid only matches the dataset PCA; use them only if no item needs a fresh computation
    pre = [fx.load_precomputed(model, it.uid, ex.tokens_root(it.uid)) if it.uid and fx.needs_pca(model, upsampling)
           else None for it in items]
    all_pre = all(p is not None for p in pre)
    same_ds = len({it.dataset for it in items}) == 1 and items[0].dataset is not None
    for i, it in enumerate(items):
        if pre[i] is not None and (all_pre or same_ds):
            out[i] = pre[i]
            continue
        hit = fx.RAW_CACHE.get((model, upsampling, fx.image_key(it.img)))
        if hit is not None:
            out[i] = hit
        else:
            todo.append(i)
    if todo:
        res = gpu_fn(model, upsampling, [items[i].img for i in todo])
        for i, r in zip(todo, res):
            fx.RAW_CACHE.put((model, upsampling, fx.image_key(items[i].img)), r)
            out[i] = r
    if any(o is not None and o.get("projected") for o in out) and not all(o.get("projected") for o in out):
        # mixed (examples of one dataset, some shipped, some fresh): project the fresh ones with the dataset PCA
        pf = ex.pca_file(model, items[0].dataset)
        z = np.load(pf)
        pca = dict(mean=z["mean"], comp=z["comp"], scale=float(z["scale"]))
        out = [o if o.get("projected") else dict(o, grid=fx.project(o["grid"], pca), projected=True) for o in out]
    return out

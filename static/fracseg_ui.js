// fracseg demo: the scribble canvas (image view) and the paint menu.
// Adapted from Joe's scribble tool v1 (11 Dec 2026): same colours, brush, eraser, zoom/pan, undo.
//
// One canvas per tab ("seg" = Segment, "tr" = Transfer). The scribbles live here in the browser, one label array
// per image (0 = none, 1-6 = phase), kept per image key so going back to an image keeps its scribbles.
// Python sends the images as JSON in the canvas component's value; when the Run button is pressed, FS.dump(tab)
// returns the scribbles as PNG data URLs (pixel value = phase number), which go to Python with the run.
(function () {
  "use strict";
  if (window.FS) return;
  const COLOURS = ["#000000", "#e6194b", "#3cb44b", "#4363d8", "#ffe119", "#f58231", "#911eb4"];
  const RGB = COLOURS.map(h => [1, 3, 5].map(i => parseInt(h.substr(i, 2), 16)));
  const NCLS = 6;

  function T(tab) {
    if (!FS.tabs[tab]) FS.tabs[tab] = {images: [], cur: 0, cls: 1, brush: 8, alpha: 0.7, store: {}, undo: [],
                                       view: {s: 1, x: 0, y: 0}, el: null, bitmap: null, ov: null, nonce: null};
    return FS.tabs[tab];
  }

  const FS = {
    tabs: {},
    COLOURS,

    // ---- called by the canvas component (js_on_load and on every new value)
    attach(tab, element, value) {
      const t = T(tab);
      t.el = element;
      const stage = element.querySelector(".fs-stage");
      if (!stage) return;
      if (!stage._fsBound) { bindStage(tab, stage); stage._fsBound = true; }
      let data = null;
      try { data = value ? JSON.parse(value) : null; } catch (e) { data = null; }
      if (data && data.nonce !== t.nonce) {
        t.nonce = data.nonce;
        if (data.reset_keys) for (const k of data.reset_keys) delete t.store[k];
        t.images = data.images || [];
        t.cur = Math.min(Math.max(data.cur || 0, 0), Math.max(t.images.length - 1, 0));
        t.names = data.names || [];
        open(tab, t.cur);
      } else if (t.images.length) {
        open(tab, t.cur);
      } else {
        hud(tab);
      }
    },

    // ---- scribbles out (for the Run button): JSON {key: dataURL}
    dump(tab) {
      const t = T(tab);
      const out = {};
      for (const im of t.images) {
        const lab = t.store[im.key];
        if (!lab) continue;
        let any = false;
        for (let i = 0; i < lab.length; i++) if (lab[i]) { any = true; break; }
        out[im.key] = any ? toPng(lab, im.w, im.h) : "";
      }
      return JSON.stringify({cur: t.cur, scribbles: out});
    },
    cur(tab) { return T(tab).cur; },
    go(tab, i) { open(tab, i); },
    setClass(tab, c) { T(tab).cls = c; paintMenuSync(tab); hud(tab); },
    setBrush(tab, b) { T(tab).brush = Math.max(1, Math.min(60, b)); paintMenuSync(tab); hud(tab); },
    setAlpha(tab, a) { const t = T(tab); t.alpha = a; if (t.images.length) repaint(tab); },
    clear(tab) {
      const t = T(tab), im = t.images[t.cur]; if (!im) return;
      const lab = t.store[im.key]; t.undo.push({key: im.key, data: lab.slice()}); lab.fill(0); repaint(tab); counts(tab);
    },
    resetExample(tab) {
      const t = T(tab), im = t.images[t.cur]; if (!im || !im.scrib) return;
      delete t.store[im.key]; open(tab, t.cur);
    },
    undoLast(tab) {
      const t = T(tab), u = t.undo.pop(), im = t.images[t.cur]; if (!u || !im || u.key !== im.key) return;
      t.store[im.key].set(u.data); repaint(tab); counts(tab);
    },
    fit(tab) { fit(tab); },
  };
  window.FS = FS;

  // ------------------------------------------------------------------------------------------ image loading
  function loadImage(src) {
    return new Promise((ok, bad) => { const im = new Image(); im.onload = () => ok(im); im.onerror = bad; im.src = src; });
  }
  async function labelsFrom(src, w, h) {
    const lab = new Uint8Array(w * h);
    if (!src) return lab;
    try {
      const im = await loadImage(src);
      const c = document.createElement("canvas"); c.width = w; c.height = h;
      const g = c.getContext("2d"); g.drawImage(im, 0, 0);
      const d = g.getImageData(0, 0, w, h).data;
      for (let p = 0; p < lab.length; p++) lab[p] = d[4 * p] <= NCLS ? d[4 * p] : 0;
    } catch (e) { console.warn("scribbles not loaded", e); }
    return lab;
  }
  function toPng(lab, w, h) {
    const c = document.createElement("canvas"); c.width = w; c.height = h;
    const g = c.getContext("2d"), im = g.createImageData(w, h), d = im.data;
    for (let p = 0; p < lab.length; p++) { const v = lab[p]; d[4 * p] = d[4 * p + 1] = d[4 * p + 2] = v; d[4 * p + 3] = 255; }
    g.putImageData(im, 0, 0); return c.toDataURL("image/png");
  }

  async function open(tab, i) {
    const t = T(tab);
    if (!t.el || !t.images.length) { hud(tab); return; }
    i = Math.min(Math.max(i, 0), t.images.length - 1);
    t.cur = i;
    const im = t.images[i];
    const token = (t._token = (t._token || 0) + 1);
    const bmp = await loadImage(im.src);
    if (!t.store[im.key]) t.store[im.key] = await labelsFrom(im.scrib, im.w, im.h);
    if (token !== t._token) return;               // a newer open() started meanwhile
    t.bitmap = bmp;
    const cImg = t.el.querySelector(".fs-img"), cOv = t.el.querySelector(".fs-ov");
    if (!cImg) return;
    cImg.width = cOv.width = im.w; cImg.height = cOv.height = im.h;
    cImg.getContext("2d").drawImage(bmp, 0, 0);
    t.ov = cOv.getContext("2d").createImageData(im.w, im.h);
    repaint(tab); fit(tab); counts(tab); hud(tab);
    const nav = t.el.querySelector(".fs-nav");
    if (nav) nav.style.display = t.images.length > 1 ? "flex" : "none";
    const lbl = t.el.querySelector(".fs-count");
    if (lbl) lbl.textContent = `image ${i + 1} of ${t.images.length}`;
    if (t.onNav) t.onNav(i);
  }

  // ------------------------------------------------------------------------------------------ drawing
  function paint(tab, x0, y0, x1, y1) {
    const t = T(tab), im = t.images[t.cur], lab = t.store[im.key], d = t.ov.data, W = im.w, A = Math.round(t.alpha * 255);
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
      const p = y * W + x, v = lab[p], q = 4 * p;
      if (v) { d[q] = RGB[v][0]; d[q + 1] = RGB[v][1]; d[q + 2] = RGB[v][2]; d[q + 3] = A; } else d[q + 3] = 0;
    }
    t.el.querySelector(".fs-ov").getContext("2d").putImageData(t.ov, 0, 0, x0, y0, x1 - x0, y1 - y0);
  }
  function repaint(tab) { const t = T(tab), im = t.images[t.cur]; if (im && t.ov) paint(tab, 0, 0, im.w, im.h); }
  function dab(tab, cx, cy, box) {
    const t = T(tab), im = t.images[t.cur], lab = t.store[im.key], r = t.brush / 2, r2 = r * r;
    const x0 = Math.max(0, Math.floor(cx - r)), x1 = Math.min(im.w, Math.ceil(cx + r) + 1);
    const y0 = Math.max(0, Math.floor(cy - r)), y1 = Math.min(im.h, Math.ceil(cy + r) + 1);
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
      const dx = x + .5 - cx, dy = y + .5 - cy;
      if (dx * dx + dy * dy <= r2) lab[y * im.w + x] = t.cls;
    }
    box[0] = Math.min(box[0], x0); box[1] = Math.min(box[1], y0); box[2] = Math.max(box[2], x1); box[3] = Math.max(box[3], y1);
    if (x1 > x0 && y1 > y0) paint(tab, x0, y0, x1, y1);
  }
  function line(tab, a, b, box) {
    const t = T(tab), n = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / Math.max(1, t.brush / 4)));
    for (let i = 1; i <= n; i++) dab(tab, a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n, box);
  }

  // ------------------------------------------------------------------------------------------ view
  function applyView(tab) {
    const t = T(tab);
    for (const c of t.el.querySelectorAll("canvas")) {
      c.style.transformOrigin = "0 0";
      c.style.transform = `translate(${t.view.x}px,${t.view.y}px) scale(${t.view.s})`;
    }
  }
  function fit(tab) {
    const t = T(tab), im = t.images[t.cur], stage = t.el && t.el.querySelector(".fs-stage");
    if (!im || !stage) return;
    const W = stage.clientWidth || 600, H = stage.clientHeight || 500;
    t.view.s = Math.min(W / im.w, H / im.h) * 0.98;
    t.view.x = (W - im.w * t.view.s) / 2; t.view.y = (H - im.h * t.view.s) / 2; applyView(tab); hud(tab);
  }
  function hud(tab) {
    const t = T(tab), h = t.el && t.el.querySelector(".fs-hud");
    if (!h) return;
    const im = t.images[t.cur];
    if (!im) { h.textContent = "Choose an example or upload an image (menu on the right)."; return; }
    const nm = t.cls ? (t.names[t.cls - 1] ? `phase ${t.cls} (${t.names[t.cls - 1]})` : `phase ${t.cls}`) : "eraser";
    h.textContent = `${im.name} · ${im.w}×${im.h} · ${nm} · brush ${t.brush}px · zoom ${(t.view.s * 100).toFixed(0)}%`;
  }
  function counts(tab) {
    const t = T(tab), im = t.images[t.cur], n = new Array(NCLS + 1).fill(0);
    if (im && t.store[im.key]) for (const v of t.store[im.key]) n[v]++;
    document.querySelectorAll(`.fs-paint[data-tab="${tab}"] [data-count]`).forEach(el => {
      const k = +el.dataset.count; el.textContent = n[k] ? n[k].toLocaleString() + " px" : "";
    });
  }
  function paintMenuSync(tab) {
    const t = T(tab);
    document.querySelectorAll(`.fs-paint[data-tab="${tab}"] [data-cls]`).forEach(el =>
      el.classList.toggle("sel", +el.dataset.cls === t.cls));
    document.querySelectorAll(`.fs-paint[data-tab="${tab}"] .fs-bval`).forEach(el => el.textContent = t.brush);
    document.querySelectorAll(`.fs-paint[data-tab="${tab}"] input.fs-brush`).forEach(el => el.value = t.brush);
  }
  FS.paintMenuSync = paintMenuSync;
  FS.counts = counts;

  // ------------------------------------------------------------------------------------------ mouse
  function bindStage(tab, stage) {
    const t = T(tab);
    let drawing = false, panning = false, last = null, box = null, before = null;
    const toImg = e => { const r = stage.getBoundingClientRect(); return [(e.clientX - r.left - t.view.x) / t.view.s, (e.clientY - r.top - t.view.y) / t.view.s]; };
    stage.addEventListener("contextmenu", e => e.preventDefault());
    stage.addEventListener("pointerdown", e => {
      const im = t.images[t.cur]; if (!im || !t.store[im.key]) return;
      stage.setPointerCapture(e.pointerId);
      if (e.button === 2 || e.button === 1 || e.shiftKey) { panning = true; last = [e.clientX, e.clientY]; return; }
      if (e.button !== 0) return;
      drawing = true; before = t.store[im.key].slice(); box = [1e9, 1e9, -1, -1];
      last = toImg(e); dab(tab, last[0], last[1], box);
    });
    stage.addEventListener("pointermove", e => {
      if (panning) { t.view.x += e.clientX - last[0]; t.view.y += e.clientY - last[1]; last = [e.clientX, e.clientY]; applyView(tab); return; }
      if (!drawing) return;
      const p = toImg(e); line(tab, last, p, box); last = p;
    });
    stage.addEventListener("pointerup", () => {
      if (drawing) { const im = t.images[t.cur]; t.undo.push({key: im.key, data: before}); if (t.undo.length > 30) t.undo.shift(); counts(tab); }
      drawing = panning = false; before = null;
    });
    stage.addEventListener("wheel", e => {
      // plain wheel scrolls the page (the app is navigated by scrolling); Ctrl/Alt + wheel zooms the image
      if (!(e.ctrlKey || e.altKey || e.metaKey) || !t.images.length) return;
      e.preventDefault();
      const r = stage.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
      const f = Math.exp(-e.deltaY * 0.0015), s = Math.min(40, Math.max(0.02, t.view.s * f));
      t.view.x = mx - (mx - t.view.x) * s / t.view.s; t.view.y = my - (my - t.view.y) * s / t.view.s; t.view.s = s; applyView(tab); hud(tab);
    }, {passive: false});
    const root = t.el;
    if (root._fsRoot) return;
    root._fsRoot = true;
    root.addEventListener("click", e => {
      const b = e.target.closest("[data-act]"); if (!b) return;
      const a = b.dataset.act;
      if (a === "prev") open(tab, t.cur - 1);
      else if (a === "next") open(tab, t.cur + 1);
      else if (a === "fit") fit(tab);
    });
    if (!t._resize) { t._resize = true; window.addEventListener("resize", () => t.images.length && fit(tab)); }
  }

  // keyboard shortcuts (1-6 phase, E eraser, [ ] brush, Ctrl+Z undo) for the tab whose canvas is on screen
  document.addEventListener("keydown", e => {
    if (["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName)) return;
    const tab = Object.keys(FS.tabs).find(k => { const el = FS.tabs[k].el; return el && el.offsetParent !== null; });
    if (!tab) return;
    const t = T(tab), k = e.key;
    if (k >= "1" && k <= String(NCLS)) FS.setClass(tab, +k);
    else if (k === "e" || k === "E") FS.setClass(tab, 0);
    else if (k === "[") FS.setBrush(tab, t.brush - (t.brush > 10 ? 2 : 1));
    else if (k === "]") FS.setBrush(tab, t.brush + (t.brush >= 10 ? 2 : 1));
    else if ((k === "z" || k === "Z") && (e.ctrlKey || e.metaKey)) { e.preventDefault(); FS.undoLast(tab); }
  });
})();

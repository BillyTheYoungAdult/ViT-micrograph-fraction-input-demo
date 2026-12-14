"""Browser check of the app (Playwright + Chromium): opens the app, checks the precomputed example, paints, runs,
switches overlays, runs the Transfer tab, and exports. Saves screenshots to the folder given.

    python app.py &          # first, in another shell
    .venv/bin/python tests/ui_check.py [--url http://127.0.0.1:7860] [--out /tmp/ui] [--password PW]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from playwright.sync_api import sync_playwright


def wait_text(page, sel, text, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if text in (page.locator(sel).first.inner_text() or ""):
            return True
        time.sleep(0.5)
    raise TimeoutError(f"{text!r} not in {sel} after {timeout} s: {page.locator(sel).first.inner_text()[:300]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:7860")
    ap.add_argument("--out", default="/tmp/ui")
    ap.add_argument("--password", default="")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    errors = []
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1500, "height": 1000})
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(a.url)
        if a.password:
            page.fill("input[type=text]", "sam"); page.fill("input[type=password]", a.password)
            page.keyboard.press("Enter")
        page.wait_for_selector("#canvas_seg .fs-img", timeout=120000)
        time.sleep(6)
        page.screenshot(path=str(out / "01_open.png"), full_page=True)
        hud = page.locator("#canvas_seg .fs-hud").inner_text()
        print("HUD:", hud)
        # paint one stroke of phase 1 in the middle of the image
        box = page.locator("#canvas_seg .fs-stage").bounding_box()
        page.keyboard.press("1")
        page.mouse.move(box["x"] + box["width"] * 0.45, box["y"] + box["height"] * 0.5)
        page.mouse.down(); page.mouse.move(box["x"] + box["width"] * 0.55, box["y"] + box["height"] * 0.52, steps=8); page.mouse.up()
        counts = page.locator(".fs-paint[data-tab=seg] [data-count='1']").inner_text()
        print("phase 1 count after stroke:", counts)
        page.get_by_role("button", name="Run with these settings").first.click()
        wait_text(page, "#component-0, body", "Done", 300)
        time.sleep(2)
        page.screenshot(path=str(out / "02_after_run.png"), full_page=True)
        # error map overlay
        page.get_by_label("Error map").first.check()
        time.sleep(3)
        page.screenshot(path=str(out / "03_error_map.png"), full_page=True)
        # Transfer tab
        page.get_by_role("tab", name="Transfer (several images)").click()
        time.sleep(1)
        page.get_by_role("button", name="Load these images").click()
        page.wait_for_function("() => window.FS && window.FS.tabs.tr && window.FS.tabs.tr.images.length > 1", timeout=60000)
        time.sleep(3)
        page.screenshot(path=str(out / "04_transfer_loaded.png"), full_page=True)
        page.get_by_role("button", name="Run with these settings").first.click()
        t0 = time.time()
        while time.time() - t0 < 600:
            txt = page.locator("body").inner_text()
            if "Done" in txt.split("Transfer (several images)")[-1] or "Error:" in txt:
                break
            time.sleep(1)
        time.sleep(2)
        page.screenshot(path=str(out / "05_transfer_done.png"), full_page=True)
        # step to image 3 with the canvas arrows: the results should follow
        page.locator("#canvas_tr [data-act=next]").click(); time.sleep(1)
        page.locator("#canvas_tr [data-act=next]").click(); time.sleep(4)
        print("results header after 2x next:", page.locator("h3").filter(has_text="Super").last.inner_text())
        page.screenshot(path=str(out / "06_transfer_nav.png"), full_page=True)
        # export
        page.get_by_text("Export", exact=True).last.click(); time.sleep(1)
        page.get_by_role("button", name="Prepare download").last.click()
        page.wait_for_function("() => document.body.innerText.includes('fracseg_export_')", timeout=120000)
        print("export: zip offered for download")
        print("console errors:", errors[:10])
        b.close()


if __name__ == "__main__":
    main()

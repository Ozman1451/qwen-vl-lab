"""Screenshot the 3D model: every deck station (desktop) and a few on a phone viewport."""
import sys
from playwright.sync_api import sync_playwright
ids = sys.argv[1].split(',') if len(sys.argv) > 1 else None
W, H = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (1440, 900)
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
    pg = b.new_page(viewport={'width': W, 'height': H}, device_scale_factor=1)
    errs = []
    pg.on('pageerror', lambda e: errs.append(str(e)))
    pg.goto('file:///home/claude/qwen-vl-lab/lab3d/index.html'); pg.wait_for_timeout(3500)
    ids = ids or pg.evaluate('window.L3D.WALKS.deck')
    for i in ids:
        pg.evaluate(f"() => {{ window.L3D.showInfo('{i}'); window.L3D.focus('{i}'); }}")
        pg.wait_for_timeout(1300)
        pg.screenshot(path=f'/tmp/d_{i}_{W}.png')
    print('errors', errs)
    b.close()

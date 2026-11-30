"""Screenshot every chapter at a given width; build contact sheets.
usage: python3 tools/shootall.py <html> <outdir> <width> [math]"""
import sys, asyncio, os
from playwright.async_api import async_playwright
from PIL import Image
html, out, width = sys.argv[1], sys.argv[2], int(sys.argv[3])
math = len(sys.argv) > 4
ids = ['map','patches','vit','merger','splice','mrope','layer','stack','kv','output','tasks','qwen3','identity']
os.makedirs(out, exist_ok=True)
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path='/usr/bin/google-chrome', args=['--allow-file-access-from-files'])
        h = 900 if width > 600 else 844
        pg = await b.new_page(viewport={'width': width, 'height': h})
        errs = []
        pg.on('pageerror', lambda e: errs.append(f'pageerror: {e}'))
        pg.on('console', lambda m: errs.append(f'{m.type}: {m.text}') if m.type == 'error' and 'TUNNEL' not in m.text else None)
        await pg.goto('file://' + html)
        await pg.wait_for_timeout(1200)
        if math:
            await pg.click('#mathsw'); await pg.wait_for_timeout(400)
        for i, mid in enumerate(ids):
            el = await pg.query_selector(f'#m-{mid}')
            await el.scroll_into_view_if_needed()
            await pg.wait_for_timeout(250)
            await el.screenshot(path=f'{out}/{i:02d}-{mid}.png')
        print('errors:', errs[:10])
        await b.close()
asyncio.run(main())

"""Screenshot a built page at desktop and phone widths and print console errors.
usage: python3 tools/shoot.py <html> <outprefix> [selector-to-scroll ...]"""
import sys, asyncio
from playwright.async_api import async_playwright
html, out = sys.argv[1], sys.argv[2]
sels = sys.argv[3:]
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path='/usr/bin/google-chrome', args=['--allow-file-access-from-files'])
        for name, w, h in [('desk', 1280, 900), ('phone', 390, 844)]:
            pg = await b.new_page(viewport={'width': w, 'height': h}, device_scale_factor=1)
            errs = []
            pg.on('console', lambda m: errs.append(f'{m.type}: {m.text}') if m.type in ('error', 'warning') else None)
            pg.on('pageerror', lambda e: errs.append(f'pageerror: {e}'))
            await pg.goto('file://' + html)
            await pg.wait_for_timeout(1500)
            await pg.screenshot(path=f'{out}-{name}-top.png')
            for i, s in enumerate(sels):
                try:
                    await pg.evaluate(f"document.querySelector('{s}').scrollIntoView()")
                    await pg.wait_for_timeout(500)
                    await pg.screenshot(path=f'{out}-{name}-{i}.png')
                except Exception as e:
                    errs.append(f'scroll {s}: {e}')
            print(name, 'errors:', errs[:12])
            await pg.close()
        await b.close()
asyncio.run(main())

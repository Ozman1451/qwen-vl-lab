import asyncio, sys
from playwright.async_api import async_playwright
url = sys.argv[1]
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path='/usr/bin/google-chrome', args=['--allow-file-access-from-files','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist'])
        for name, w, h in [('desk', 1280, 800), ('phone', 390, 844)]:
            pg = await b.new_page(viewport={'width': w, 'height': h})
            errs = []
            pg.on('pageerror', lambda e: errs.append(str(e)))
            pg.on('console', lambda m: errs.append(m.text) if m.type == 'error' and 'fonts' not in m.text and 'TUNNEL' not in m.text else None)
            await pg.goto(url); await pg.wait_for_timeout(2500)
            await pg.screenshot(path=f'/tmp/shots/3d-{name}-overview.png')
            if name == 'desk':
                await pg.click('#flowbtn'); await pg.click('[data-view="decoder"]'); await pg.wait_for_timeout(1500)
                await pg.screenshot(path='/tmp/shots/3d-desk-decoder.png')
                await pg.evaluate("document.querySelector('[data-close]') && document.querySelector('[data-close]').click()")
                await pg.click('[data-view="inside"]'); await pg.wait_for_timeout(1500)
                await pg.screenshot(path='/tmp/shots/3d-desk-inside.png')
                # tap center of the canvas
                await pg.mouse.click(640, 420); await pg.wait_for_timeout(500)
                await pg.screenshot(path='/tmp/shots/3d-desk-tap.png')
            print(name, 'errors', errs[:6], await pg.evaluate('!!window.__ready'))
            await pg.close()
        await b.close()
asyncio.run(main())

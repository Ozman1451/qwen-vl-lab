import asyncio, subprocess, sys, time, os
from playwright.async_api import async_playwright
root = sys.argv[1]; trace = sys.argv[2]
srv = subprocess.Popen([sys.executable, '-m', 'http.server', '8765', '--bind', '127.0.0.1'], cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1.0)
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path='/usr/bin/google-chrome', args=['--no-proxy-server'])
        for name, w in [('desk', 1280), ('phone', 390)]:
            pg = await b.new_page(viewport={'width': w, 'height': 900})
            errs = []
            pg.on('pageerror', lambda e: errs.append(str(e)))
            pg.on('console', lambda m: errs.append(m.text) if m.type == 'error' and 'TUNNEL' not in m.text and 'fonts' not in m.text else None)
            await pg.goto('http://127.0.0.1:8765/index.html'); await pg.wait_for_timeout(600)
            await pg.screenshot(path=f'/tmp/shots/v-{name}-empty.png')
            await pg.set_input_files('#file', trace); await pg.wait_for_timeout(1500)
            # pick a token on the similarity frames
            cv = await pg.query_selector('#simframes canvas')
            if cv:
                await cv.scroll_into_view_if_needed(); await pg.wait_for_timeout(200)
                bb = await cv.bounding_box(); await pg.mouse.click(bb['x'] + bb['width'] * 0.3, bb['y'] + bb['height'] * 0.72); await pg.wait_for_timeout(400)
            await pg.screenshot(path=f'/tmp/shots/v-{name}-full.png', full_page=True)
            print(name, 'errors:', errs[:8])
            await pg.close()
        await b.close()
try:
    asyncio.run(main())
finally:
    srv.terminate()

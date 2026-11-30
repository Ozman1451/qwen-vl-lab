import asyncio, sys
from playwright.async_api import async_playwright
html = sys.argv[1]
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path='/usr/bin/google-chrome', args=['--allow-file-access-from-files'])
        pg = await b.new_page(viewport={'width': 1280, 'height': 900})
        errs = []
        pg.on('pageerror', lambda e: errs.append(str(e)))
        await pg.goto('file://' + html); await pg.wait_for_timeout(800)
        await pg.click('#mathsw'); await pg.wait_for_timeout(800)
        n = await pg.evaluate("document.querySelectorAll('.katex').length")
        bad = await pg.evaluate("[...document.querySelectorAll('.katex-error')].map(e=>e.title||e.textContent).slice(0,20)")
        raw = await pg.evaluate("[...document.querySelectorAll('.rawtex')].map(e=>e.textContent).slice(0,5)")
        empty = await pg.evaluate("[...document.querySelectorAll('.tex.ex')].filter(e=>!e.textContent.trim()).map(e=>e.dataset.ex)")
        print('katex nodes', n, 'errors', bad, 'raw', raw, 'empty examples', empty, 'pageerrors', errs)
        # interactions: click steps, build, sliders
        await pg.click('[data-step="0"][data-mod="kv"]'); await pg.wait_for_timeout(200)
        await pg.click('[data-act="dec30"]'); await pg.wait_for_timeout(200)
        await pg.click('#res button[data-w="1920"]'); await pg.wait_for_timeout(500)
        await pg.fill('#dur', '60'); await pg.dispatch_event('#dur', 'input'); await pg.wait_for_timeout(500)
        await pg.select_option('#fps', '4'); await pg.wait_for_timeout(500)
        mini = await pg.text_content('#mini')
        print('after changes:', mini, 'pageerrors', errs)
        el = await pg.query_selector('#m-kv'); await el.screenshot(path='/tmp/shots/kv-1080p.png')
        el = await pg.query_selector('#m-mrope'); await el.screenshot(path='/tmp/shots/mrope-math.png')
        el = await pg.query_selector('#m-patches'); await el.screenshot(path='/tmp/shots/patches-math.png')
        await b.close()
asyncio.run(main())

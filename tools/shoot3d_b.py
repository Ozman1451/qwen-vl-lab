import asyncio
from playwright.async_api import async_playwright
url='file:///home/claude/qwen-vl-lab/lab3d/index.html'
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path='/usr/bin/google-chrome', args=['--allow-file-access-from-files','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist'])
        for name, w, h in [('desk', 1280, 800), ('phone', 390, 844)]:
            pg = await b.new_page(viewport={'width': w, 'height': h}); errs=[]
            pg.on('pageerror', lambda e: errs.append(str(e)))
            await pg.goto(url); await pg.wait_for_timeout(2000)
            await pg.screenshot(path=f'/tmp/shots/3d2-{name}-overview.png')
            for key in (['dm', 'vm'] if name == 'desk' else ['dm']):
                await pg.evaluate(f"(()=>{{const L=window.__lab; L.showInfo('{ 'dec4' if key=='dm' else 'vit7'}'); document.querySelector('[data-inside]').click();}})()")
                await pg.wait_for_timeout(1600)
                await pg.screenshot(path=f'/tmp/shots/3d2-{name}-{key}.png')
            if name=='desk':
                await pg.click('[data-view="decoder"]'); await pg.wait_for_timeout(1400); await pg.screenshot(path='/tmp/shots/3d2-desk-decoder.png')
            print(name, errs[:5])
            await pg.close()
        await b.close()
asyncio.run(main())

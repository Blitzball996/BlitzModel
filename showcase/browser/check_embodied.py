from pathlib import Path
import os
import json
from playwright.sync_api import sync_playwright

root=Path(__file__).resolve().parent
checks = root / "checks"
checks.mkdir(exist_ok=True)
with sync_playwright() as api:
    b=api.chromium.launch(executable_path=os.environ.get("BLITZ_BROWSER"),headless=True,args=["--disable-background-networking"])
    page=b.new_page(viewport={"width":1370,"height":875},offline=True)
    errors=[]
    page.on("pageerror",lambda ex:errors.append(str(ex)))
    page.goto((root.parent/"Blitz-交互实验室.html").as_uri())
    page.screenshot(path=checks/"embodied_window.png")
    print('errors',errors,flush=True)
    page.set_default_timeout(15000)
    assert '24' in page.locator('#counter').inner_text()
    assert '7.53' in page.locator('#stats').inner_text()
    assert page.locator(".route").count()==4
    page.click("#routeshared")
    assert page.locator("#routeshared").get_attribute("aria-pressed")=="false"
    page.click("#routeshared")
    assert page.locator("#routeshared").get_attribute("aria-pressed")=="true"
    page.click('#play')
    page.wait_for_timeout(600)
    page.click('#play')
    print(page.locator('#counter').inner_text())
    assert 0<int(page.locator('#time').input_value())<24
    page.click('#next')
    page.click('#prev')
    page.click('#routemodel')
    page.click('#routemodel')
    page.select_option('#seed','10000')
    page.click('[data-scene=jam]')
    assert '停机' in page.locator('#statemodel').inner_text()
    page.click('[data-scene=nominal]')
    page.click('#prevSeed')
    page.click('[data-scene=gust]')
    with page.expect_download() as dl:
        page.click('#save')
    print(dl.value.suggested_filename)
    exported=json.loads(dl.value.path().read_text(encoding="utf8"))
    assert exported["runs"]==page.evaluate('DATA["10031"].gust')
    assert page.evaluate("""() => {
        let count=0;
        for (const s of seeds) for (const m of Object.keys(DATA[s])){
            seed=s;scene=m;load();
            for(const k of keys){
                const r=runs[k]; if(r.points.length!==r.steps+1 || r.actions.length!==r.steps || r.errors.length!==r.steps) return -1;
                if(r.success !== (m!=='jam'&&(k!=='open'||m==='nominal'))) return -2;
                count++;
            }
        }
        scene='gust';seed='10031';load();return count
    }""")==384
    print('384 trajectories passed')
    for w in [390,850,1280]:
        page.set_viewport_size(dict(width=w,height=800))
        page.wait_for_timeout(130)
        page.screenshot(path=checks/f"embodied_{w}.png",full_page=True)
        print('width',w,page.evaluate('document.documentElement.scrollWidth'),flush=True)
    assert not errors,errors
    b.close()

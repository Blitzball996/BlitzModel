from pathlib import Path
import os
import json
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parent
checks = root / "checks"
checks.mkdir(exist_ok=True)
with sync_playwright() as api:
    b=api.chromium.launch(executable_path=os.environ.get("BLITZ_BROWSER"),headless=True,args=["--disable-background-networking"])
    p=b.new_page(viewport={"width":1370,"height":875},offline=True)
    errors=[]
    p.on("pageerror",lambda ex:errors.append(str(ex)))
    p.goto((root.parent/"Blitz-交互实验室.html").as_uri())
    p.set_default_timeout(40000)
    metrics=p.evaluate("""() => {
      let diff=0,n=0,count=0,events=0;
      for (const s of seeds) {
        for(const mode of ['nominal','gust','jam']){
          let ref=DATA[s][mode].shared;
          for(let i=0;i<ref.steps;i++){
            const a=dockPolicy(ref.points[i]);
            diff=Math.max(diff,...a.map((v,j)=>Math.abs(v-ref.actions[i][j]))); n++;
          }
        }
        for(const mode of ['nominal','gust']){
          const ref=DATA[s][mode],r=ref.model,force=r.points[2].slice(2,4).map((v,j)=>v-(.82*r.points[1][2+j]+.055*r.actions[1][j]));
          for(const k of keys){
            const fresh=liveRun(r.points[0],k,force);
            if(fresh.steps!==ref[k].steps||fresh.reason!==ref[k].reason)throw Error(s+mode+k);
            count++;
          }
        }
        for(const a of [0,37,125,223,345])for(const k of keys){
          const fresh=liveRun(DATA[s].nominal.shared.points[0],k,[.24*Math.cos(a),.24*Math.sin(a)]);
          if(!fresh.points.flat().every(Number.isFinite)||fresh.steps>24||fresh.steps<2)throw Error(s+'limits');
          events++;
        }
      }
      return {n,diff,count,events}
    }""")
    print(metrics,flush=True)
    assert metrics['diff'] < .00001
    p.click('[data-scene=custom]')
    p.locator('#angle').fill('250')
    p.locator('#force').fill('170')
    assert p.evaluate('scene')=='custom'
    p.click('#rerun')
    p.wait_for_timeout(400)
    p.click('#play')
    with p.expect_download() as dl:
        p.click('#save')
    d=json.loads(dl.value.path().read_text(encoding='utf8'))
    assert d['scenario']=='custom' and len(d['checkpoint_sha256'])==64 and abs(sum(i*i for i in d['impulse'])-.17**2)<1e-7
    p.evaluate('seek(end)')
    for w in [390,850,1280]:
        p.set_viewport_size(dict(width=w,height=820))
        p.wait_for_timeout(150)
        p.screenshot(path=checks/f'custom_{w}.png',full_page=True)
        assert p.evaluate('document.documentElement.scrollWidth')<=w
    p.click('[data-scene=jam]')
    assert p.locator('#adjust').is_hidden()
    print('live controls OK',errors)
    assert not errors
    b.close()

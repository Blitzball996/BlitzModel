from pathlib import Path
import os
from playwright.sync_api import sync_playwright

root=Path(__file__).resolve().parent
checks = root / "checks"
checks.mkdir(exist_ok=True)
with sync_playwright() as api:
    b=api.chromium.launch(executable_path=os.environ.get("BLITZ_BROWSER"),headless=True,args=["--disable-background-networking"])
    page=b.new_page(viewport={"width":1300,"height":920},offline=True)
    errors=[]
    page.on("pageerror",lambda ex:errors.append(str(ex)))
    page.goto((root.parent/"Blitz-首发方向研究.html").as_uri())
    page.set_default_timeout(15000)
    page.screenshot(path=checks/"market-top.png")
    assert page.locator("#bars .bar").count()==7
    page.locator("#more").click()
    assert page.locator("#bars .bar").count()==22
    page.locator("#metric button").nth(1).click()
    page.select_option("#cohort","EverAI酱")
    assert page.locator("#bars .bar").count()==6
    assert page.locator("#gh .bar").count()==6
    assert page.locator("#repos a").count()==24
    for i,num in enumerate([500,40,20,120,500,50,12,145]):
        page.locator("#inputs input").nth(i).fill(str(num))
    msg=page.locator("#decision").inner_text()
    assert "A 较高" in msg and "B 较高" in msg
    for w in [390,820,1280]:
        page.set_viewport_size({"width":w,"height":850})
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), w
    assert not errors, errors
    print("Offline report OK; interactive sorting, cohort filter, pilot calculator and 3 widths passed")
    b.close()

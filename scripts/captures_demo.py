"""Optional browser checks with Playwright and a local installation of Edge."""
from pathlib import Path
import json
from playwright.sync_api import sync_playwright

dest = Path('docs/finalisation/captures_demo')
dest.mkdir(exist_ok=True)
with sync_playwright() as manager:
    browser = manager.chromium.launch(channel='msedge', headless=True)
    page = browser.new_page(viewport={'width':1500,'height':1050})
    page.set_default_timeout(15000)
    page.goto('http://127.0.0.1:8513')
    def shot(name):
        page.wait_for_timeout(2200)
        page.screenshot(path=dest/(name+'.png'))
    def visit(name):
        page.get_by_text(name,exact=True).first.click()
        page.get_by_role('heading',name=name,exact=True).wait_for()
    def run():
        page.get_by_role('button', name='Lancer l’analyse').click()
        page.get_by_text('Rapport JSON',exact=True).first.wait_for()
    page.get_by_text('Accueil',exact=True).wait_for()
    shot('01-accueil')
    visit('Analyse forensic')
    page.get_by_role('combobox').first.click()
    page.get_by_text('Importer une image',exact=True).last.click()
    page.locator('input[type=file]').set_input_files('data/raw/comofod/CoMoFoD_small_v2/002_F.png')
    run()
    shot('02-analyse')
    for label in ['Masque PNG','Superposition PNG','Rapport JSON']:
        with page.expect_download() as download:
            page.get_by_text(label,exact=True).click()
        raw = download.value.path().read_bytes()
        if label.endswith('PNG'):
            assert raw.startswith(b'\x89PNG')
        else:
            assert json.loads(raw)['score_correspondances'] == 14
        print(label,len(raw),flush=True)
    page.reload()
    page.get_by_text('Accueil',exact=True).wait_for()
    visit('Comparaison des méthodes')
    run()
    page.get_by_text('Rapport JSON',exact=True).nth(2).wait_for()
    page.get_by_role('heading',name='Original',exact=True).evaluate("e => e.scrollIntoView({block:'start'})")
    shot('03-comparaison')
    visit('Laboratoire Computer Vision')
    page.get_by_role('button', name='Lancer l’analyse').click()
    page.get_by_text('Pipeline SIFT',exact=True).wait_for()
    shot('04-laboratoire')
    visit('Résultats expérimentaux')
    page.get_by_role('tab',name='Par scène').wait_for()
    shot('05-resultats')
    visit('Architecture et méthodologie')
    shot('06-architecture')
    browser.close()

"""Run from project root with both demo servers running."""
import base64
import io
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image
from streamlit.testing.v1 import AppTest

v5 = Path('results/training_v5')
lock = json.loads((v5/'frozen.json').read_text())
seal = json.loads((v5/'evaluation/seal.json').read_text())
files = {**lock['code'], **{r['path']:r['sha256'] for r in lock['runs']},
         'models/sift_config.json':lock['sift'], 'results/training_v5/frozen.json':seal['frozen'],
         'docs/finalisation/EXPERIMENTAL_PROTOCOL_V5.md':lock['protocol'],
         'src/sift_detector.py':seal['sift_source'], 'scripts/evaluate_v5.py':seal['script'],
         'results/scene_v5/sha256.json':lock['manifest_lock'],
         **json.loads(Path('results/scene_v5/sha256.json').read_text())}
for path, digest in files.items():
    assert sha256(Path(path).read_bytes()).hexdigest() == digest, path
print(len(files), 'empreintes V5 OK')
summary = v5/'summary'
scenes = pd.read_csv(summary/'scenes.csv')
for name, keys in [('macro',['model']),('fold_macro',['model','fold'])]:
    reported = pd.read_csv(summary/f'{name}.csv').set_index(keys)
    fields = ['balanced','precision','recall','f1','fpr','dice','iou']
    np.testing.assert_allclose(scenes.groupby(keys)[fields].mean(),reported[fields])
assert requests.get('http://127.0.0.1:8513/_stcore/health',timeout=5).text == 'ok'
url = 'http://127.0.0.1:8014/api/demo'
headers = {'Content-Type':'application/octet-stream'}
assert requests.post(url,data=b'invalid',headers=headers,timeout=10).status_code == 400
rows = pd.read_csv('data/processed/v5/fold1_outer.csv').set_index('sample_id')
history = pd.read_csv(summary/'predictions.csv').set_index(['sample_id','model'])
for case in ['002_O','002_F','058_F','094_F','025_O']:
    key = 'CoMoFoD_'+case
    row = rows.loc[key]
    result = requests.post(url+'?model=all',data=Path(row.image_path).read_bytes(),headers=headers,timeout=60)
    result.raise_for_status()
    out = result.json()
    def image(raw):
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(raw))))
    np.testing.assert_array_equal(image(out['original_png']),np.asarray(Image.open(row.image_path).convert('RGB')))
    truth = np.asarray(Image.open(row.mask_union_path)) > 0
    for tag in ['SIFT','M2','M4']:
        entry = out['entries'][tag]
        mask = image(entry['mask_png']) > 0
        assert mask.shape == truth.shape and image(entry['overlay_png']).shape == (*truth.shape,3)
        old = history.loc[(key,tag)]
        assert entry['report']['prediction'] == old.pred
        print(case,tag,entry['report'].get('device','cpu'),int(mask.sum()-old.ptp-old.pfp))
        assert (mask & truth).sum() == old.ptp and mask.sum() == old.ptp+old.pfp
app = AppTest.from_file(str(Path('app/dashboard.py').resolve()),default_timeout=40).run()
for i, name in enumerate(app.radio[0].options):
    app.radio[0].set_value(name).run()
    if i in (1,2,3):
        app.button[0].click().run()
    print(name,len(app.error),len(app.exception))
    assert not app.error and not app.exception
    if i in (1,2):
        assert len(app.get('download_button')) == (3 if i == 1 else 9)

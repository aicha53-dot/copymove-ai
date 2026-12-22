"""Rejouer M1 sans modifier sa décision. Exécuter depuis la racine avec -m scripts.phase1_sift."""
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from src import sift_detector as sd
from src.pipeline import read_rgb

out = Path('docs/finalisation/phase1')
out.mkdir(exist_ok=True)
cfg = json.loads(Path('models/sift_config.json').read_text())
u = pd.read_csv('data/processed/v2/unified_v2.csv').set_index('sample_id')
rows, tiles = [], []
for part, path in [('val','results/training_v3/v3_01/M1_validation.csv'),
                   ('test','results/evaluation_v4/test_M1.csv'),
                   ('external','results/evaluation_v4/external_M1.csv'),
                   ('reserve','results/evaluation_v4/reserve_M1.csv')]:
    for r in pd.read_csv(path).itertuples():
        if not r.pred:
            continue
        gray,k,n = sd.extract_features(read_rgb(Path(u.at[r.sample_id,'image_path'])),
                                      cfg['max_side'],cfg['nfeatures'])
        pairs = sd.self_matches(k,n,cfg['ratio'],cfg['min_distance'])
        score,_,keep = sd.geometric_mask(gray,k,pairs,cfg['ransac_px'])
        assert score == r.score, r.sample_id
        rest = [p for p in pairs if p not in set(keep)]
        alt = sd.geometric_mask(gray,k,rest,cfg['ransac_px'])[0]
        a,b = [np.array([k[p[i]].pt for p in keep]) for i in (0,1)]
        unique = len(np.unique(np.round(np.c_[a,b],2),axis=0))
        # Conditionnement du support spatial, invariant au changement d'échelle.
        def spread(x):
            s = np.linalg.svd(x-x.mean(0),compute_uv=False)
            return s[1]/max(s[0],1e-9)
        rows.append(dict(part=part,id=r.sample_id,scene=r.scene_id,label=r.label,
                         points=len(k),matches=len(pairs),inliers=score,other=alt,
                         other_alarm=int(alt>=cfg['image_threshold']),unique=unique,
                         redundant=int(unique<cfg['image_threshold']),
                         spread=min(spread(a),spread(b)),fraction=score/len(pairs)))
        if part in ('val','test') and not r.label:
            im = cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
            for x,y in zip(a,b):
                cv2.line(im,tuple(x.astype(int)),tuple(y.astype(int)),(0,150,255),2)
            im = cv2.resize(im,(250,250))
            cv2.putText(im,part+' '+r.group_id,(6,22),0,.65,(0,0,255),2)
            tiles.append(im)
df = pd.DataFrame(rows)
df.to_csv(out/'sift.csv',index=False)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes = plt.subplots(1,2,figsize=(12,4),layout='constrained')
for ax,key,title in zip(axes,['other_alarm','redundant'],
        ['Deuxième consensus ≥ 8 paires','Moins de 8 paires de positions distinctes']):
    for label,color,name in [(0,'#bd462e','Faux positifs'),(1,'#007e80','Vrais positifs')]:
        for i,part in enumerate(['val','test','external','reserve']):
            g = df[(df.part==part)&(df.label==label)]
            x = i+.19*(2*label-1)
            ax.bar(x,g[key].mean(),width=.36,color=color,label=name if i==0 else None)
            ax.text(x,g[key].mean()+.02,f'{g[key].sum()}/{len(g)}',ha='center',fontsize=9)
    ax.set(xticks=range(4),xticklabels=['Validation','Interne','COVERAGE','CASIA'],
           ylim=(0,1.12),title=title,ylabel='Fraction des alertes de la catégorie')
    ax.legend(ncol=2,loc='upper right',fontsize=8)
fig.savefig(out/'sift.png',dpi=150)
plt.close(fig)
# Planche privée pour inspection locale uniquement.
folder = Path('results/data_audit/private/phase1')
folder.mkdir(exist_ok=True,parents=True)
if folder.is_dir():
    while len(tiles)%5:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(folder/'phase1_fp_review.png'),np.vstack(
        [np.hstack(tiles[i:i+5]) for i in range(0,len(tiles),5)]))


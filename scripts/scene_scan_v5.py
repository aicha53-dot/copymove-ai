"""Offline retrieval for visual review. Never reads predictions."""
from pathlib import Path
from collections import Counter
from itertools import combinations
import cv2
import numpy as np
import pandas as pd

out = Path('results/scene_v5')
out.mkdir(exist_ok=True)
d = pd.read_csv('data/processed/v2/unified_v2.csv', keep_default_na=False)
a = d[(d.split!='excluded') & (d.label==0) & (d.variant=='BASE')].drop_duplicates('pixel_hash')
a = a.sort_values('group_id').reset_index(drop=True)
assert a.group_id.is_unique
rows = list(a.itertuples())
cv2.setNumThreads(4)
cv2.setRNGSeed(42)
features, train = [], []
for r in rows:
    gray = cv2.imread(r.image_path,0)
    k,f = cv2.SIFT_create(nfeatures=800 if r.dataset=='CoMoFoD' else 400).detectAndCompute(gray,None)
    if f is None:
        f = np.empty((0,128),np.float32)
    features.append((np.float32([p.pt for p in k]),f))
    train.append(f[:180])
# Global descriptor retrieval shortlists pairs with local overlap despite cropping.
pool = np.vstack(train)
ids = np.repeat(np.arange(len(train)),list(map(len,train)))
idx = cv2.flann_Index(pool,dict(algorithm=1,trees=4))
votes = Counter()
for i,f in enumerate(train):
    if not len(f):
        continue
    inds,_ = idx.knnSearch(f,5,params=dict(checks=48))
    for labels in ids[inds]:
        for j in set(labels)-{i}:
            votes[tuple(sorted((i,int(j))))]+=1
bf = cv2.BFMatcher()
records = []
for i,j in combinations(range(len(rows)),2):
    r,s = rows[i],rows[j]
    ph,dh = [(int(getattr(r,key),16)^int(getattr(s,key),16)).bit_count() for key in ('phash','dhash')]
    n = votes[i,j]
    adjacent = r.dataset==s.dataset=='CASIA_CMFD' and j-i<=5
    if not (r.dataset==s.dataset in ('CoMoFoD','COVERAGE') or adjacent or ph<=10 or dh<=8 or n>=12):
        continue
    x,f = features[i]
    y,g = features[j]
    pairs = []
    if min(len(f),len(g))>=2:
        rev = {u.queryIdx:u.trainIdx for u in bf.match(g,f)}
        pairs = [u for u,v in bf.knnMatch(f,g,k=2) if u.distance<.78*v.distance and rev[u.trainIdx]==u.queryIdx]
    count,ar,bs = 0,0.,0.
    if len(pairs)>=4:
        p = np.float32([x[u.queryIdx] for u in pairs])
        q = np.float32([y[u.trainIdx] for u in pairs])
        H,m = cv2.findHomography(p,q,cv2.RANSAC,3,maxIters=1000)
        if H is not None and m.sum()>=4:
            count = int(m.sum())
            ar,bs = [cv2.contourArea(cv2.convexHull(z[m.ravel()>0]))/(t.width*t.height)
                     for z,t in [(p,r),(q,s)]]
    records.append([r.group_id,s.group_id,r.scene_id,s.scene_id,ph,dh,n,len(pairs),count,ar,bs])
res = pd.DataFrame(records,columns='a b sa sb ph dh votes matches inliers area_a area_b'.split())
res.sort_values('inliers',ascending=False).to_csv(out/'geometry.csv',index=False)
print(len(a),len(pool),len(res))


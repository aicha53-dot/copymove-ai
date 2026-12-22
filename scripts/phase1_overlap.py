"""Repérage descriptif des recouvrements locaux entre originaux, sans modifier les splits."""
import cv2
import numpy as np
import pandas as pd
from itertools import combinations

cv2.setRNGSeed(42)
u = pd.read_csv('data/processed/v2/unified_v2.csv')
d = u[(u.dataset=='CoMoFoD')&(u.variant=='BASE')&(u.label==0)&(u.split!='excluded')]
sift = cv2.SIFT_create(nfeatures=800)
features = {}
for r in d.drop_duplicates('pixel_hash').itertuples():
    features[r] = sift.detectAndCompute(cv2.imread(r.image_path,0),None)
bf = cv2.BFMatcher()
rows = []
for a,b in combinations(features,2):
    if a.split==b.split:
        continue
    x,f = features[a]
    y,g = features[b]
    if f is None or g is None or len(g)<2:
        continue
    links = [i for i,j in bf.knnMatch(f,g,k=2) if i.distance<.7*j.distance]
    if len(links)<4:
        continue
    p = np.float32([x[i.queryIdx].pt for i in links])
    q = np.float32([y[i.trainIdx].pt for i in links])
    H,k = cv2.findHomography(p,q,cv2.RANSAC,3)
    if H is None:
        continue
    mask = k.ravel()>0
    if mask.sum()<4:
        continue
    def area(z):
        return cv2.contourArea(cv2.convexHull(z[mask]))/512**2
    rows.append(dict(a=a.group_id,b=b.group_id,split_a=a.split,split_b=b.split,
                     scene_a=a.scene_id,scene_b=b.scene_id,matches=len(p),inliers=mask.sum(),
                     area_a=area(p),area_b=area(q)))
pd.DataFrame(rows).sort_values('inliers',ascending=False).to_csv(
    'docs/finalisation/phase1/overlap.csv',index=False)


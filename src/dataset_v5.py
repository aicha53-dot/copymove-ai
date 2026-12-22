"""Read locked CoMoFoD V5 manifests from project root."""
from pathlib import Path
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
import pandas as pd
import torch
from .pipeline import read_rgb
from .dataset_v2 import transform

ROOT = Path('data/processed/v5')
LOCK = json.loads(Path('results/scene_v5/sha256.json').read_text())

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def require(ok, message):
    if not ok:
        raise ValueError(message)

def manifest(k, role):
    require(k in (1,2,3) and role in ('fit','calibration','outer'),'invalid fold or role')
    path = ROOT/f'fold{k}_{role}.csv'
    require(sha(path)==LOCK[path.as_posix()],'digest mismatch')
    d = pd.read_csv(path,keep_default_na=False)
    require(d.dataset.eq('CoMoFoD').all() and d.old_split.isin(['train','val']).all()
            and d.annotation_status.eq('validated').all() and d.role.eq(role).all()
            and d.fold.eq(k).eq(role=='outer').all() and d.sample_id.is_unique
            and d.label.isin([0,1]).all() and d.label.mean()==.5,'invalid manifest')
    return d

def native(r):
    im = read_rgb(Path(r.image_path))
    m = cv2.imread(r.mask_union_path,-1)
    require(im.shape==(512,512,3) and im.dtype==np.uint8 and m is not None
            and m.shape==(512,512) and m.dtype==np.uint8 and m.max()<=1
            and bool(m.any())==bool(r.label) and m.sum()==float(r.mask_pixels),r.sample_id)
    return im,m

def sample(r):
    im,m = native(r)
    x,y,v = transform(im,m,'median',256)
    require(x.shape==(3,256,256) and y.shape==v.shape==(1,256,256)
            and v.numpy().min()==1 and bool(y.numpy().any())==bool(r.label)
            and 0<=x.numpy().min()<=x.numpy().max()<=1,r.sample_id)
    return np.rint(x.numpy()*255).astype('uint8'),y.numpy().astype('uint8'),m

def cache(d):
    require(set(d.role) in ({'fit'},{'calibration'}),'outer data forbidden')
    n = len(d)
    x = np.empty((n,3,256,256),np.uint8)
    y = np.empty((n,1,256,256),np.uint8)
    gt = np.empty((n,512,512),np.uint8) if d.role.iloc[0]=='calibration' else None
    with ThreadPoolExecutor(5) as pool:
        for i,(a,b,m) in enumerate(pool.map(sample,d.itertuples())):
            x[i],y[i] = a,b
            if gt is not None:
                gt[i] = m
    return torch.from_numpy(x).cuda(),torch.from_numpy(y).cuda(),torch.tensor(d.label.values,device='cuda'),gt

if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    for k in (1,2,3):
        for role in ('fit','calibration','outer'):
            d = manifest(k,role)
            with ThreadPoolExecutor(5) as pool:
                for _ in pool.map(sample,d.itertuples()):
                    pass
            print(k,role,len(d),'OK',flush=True)


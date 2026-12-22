"""Run from repository root. Stage 1: inspect historical sources, no changes to old artifacts."""
import os
os.environ.setdefault("OPENCV_LOG_LEVEL","ERROR")
import cv2
import numpy as np
import pandas as pd
import json, re, hashlib, sys
from pathlib import Path as P
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

cv2.setNumThreads(1)
CFG=json.loads(P('configs/data_v2.json').read_text())
OUT,AUD,EDA=[P(CFG[k]) for k in ('output','audit','eda')]
CO,CV,CA=[P(CFG[k]) for k in ('comofod','coverage','casia')]
INDEX=P('data/processed/manifest.csv')


def prepare():
    for p in [OUT/'masks',AUD,EDA/'figures']:
        p.mkdir(exist_ok=True,parents=True)


def sha(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def save(df,p):
    tmp=p.with_suffix('.tmp')
    df.to_csv(tmp,index=False,na_rep='NA')
    tmp.replace(p)


def read(p):
    return pd.read_csv(p,keep_default_na=False,dtype={'dhash':str,'phash':str})


def binary(m,shape):
    if m.ndim==3:
        if m.shape[2]==4 and not np.all(m[:,:,3]==255):
            raise ValueError("alpha")
        if not (np.array_equal(m[:,:,0],m[:,:,1]) and np.array_equal(m[:,:,1],m[:,:,2])):
            raise ValueError("color")
        m=m[:,:,0]
    if m.shape!=shape or not np.isin(m,[0,1,255]).all() or not m.any():
        raise ValueError("shape, range or empty mask")
    return (m>0).astype(np.uint8)


def store_mask(key,m):
    path=OUT/'masks'/(key+'.png')
    if not path.exists() or not np.array_equal(cv2.imread(str(path),-1),m):
        if not cv2.imwrite(str(path),m):
            raise IOError(path)
    return path.as_posix()


def annotation(key,m,s=None,d=None):
    if s is not None:
        if not s.any() or not d.any() or not np.array_equal(s|d,m):
            raise ValueError("missing region or union mismatch")
    path=store_mask(key,m)
    n,_,stats,_=cv2.connectedComponentsWithStats(m)
    return dict(mask_union_path=path,mask_sha256=sha(path),mask_pixels=int(m.sum()),
                mask_area_ratio=m.mean(),components=n-1,smallest_component=int(stats[1:,4].min()) if n>1 else 0,
                mask_convention='source_OR_destination' if s is not None else ('official_B' if m.any() else 'zero'),
                mask_source_path=store_mask(key+'_src',s) if s is not None else 'NA',
                mask_destination_path=store_mask(key+'_dst',d) if d is not None else 'NA',
                source_pixels=int(s.sum()) if s is not None else 'NA',
                destination_pixels=int(d.sum()) if d is not None else 'NA')


@lru_cache(None)
def zero(h,w):
    return annotation(f'zero_{h}_{w}',np.zeros((h,w),np.uint8))


def features(item):
    r,mask=item
    p=P(r['image_path'])
    with Image.open(p) as im:
        fmt=im.format
        orientation=im.getexif().get(274,1)
        channels=len(im.getbands())
    if orientation!=1:
        raise ValueError((p,'orientation',orientation))
    b=cv2.imread(str(p),-1)
    if b is None or b.dtype!=np.uint8:
        raise ValueError(p)
    rgb=cv2.cvtColor(b,cv2.COLOR_GRAY2RGB if b.ndim==2 else cv2.COLOR_BGR2RGB)
    g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    h,w=g.shape
    if r['dataset']=='CoMoFoD' and (h,w)!=(512,512):
        raise ValueError(p)
    if mask is not None and (mask.shape!=g.shape or not mask.any()):
        raise ValueError(p)
    small=cv2.resize(g,(9,8),interpolation=cv2.INTER_AREA)
    freq=cv2.dct(cv2.resize(g,(32,32),interpolation=cv2.INTER_AREA).astype('float32'))[:8,:8]
    def bits(x):
        return np.packbits(x).tobytes().hex()
    hist=np.stack([cv2.calcHist([c],[0],None,[256],[0,256]).ravel() for c in (*cv2.split(rgb),g)]).astype('int64')
    prob=hist[-1]/g.size
    prob=prob[prob>0]
    # diagonal Haar residuals, unit energy
    a=g[:h//2*2,:w//2*2].astype('int16')
    hh=a[::2,::2]-a[1::2,::2]-a[::2,1::2]+a[1::2,1::2]
    lap=cv2.Laplacian(g,cv2.CV_32F)
    r.update(width=w,height=h,image_format=fmt,channels=channels,depth=8,bytes=p.stat().st_size,
             image_sha256=sha(p),pixel_hash=hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest(),
             dhash=bits(small[:,1:]>small[:,:-1]),phash=bits(freq>np.median(freq)),
             brightness=g.mean(),contrast=g.std(),entropy=-(prob*np.log2(prob)).sum(),
             laplacian_var=float(lap.var()),noise_proxy=float(np.median(np.abs(hh))/1.34898),
             edge_density=(cv2.Canny(g,100,200)>0).mean(),texture=float(np.abs(lap).mean()),
             region_texture=float(g[mask>0].std()) if mask is not None else 'NA')
    if not r['label']:
        r.update(zero(h,w))
    if 'mask_union_path' in r and bool(r['mask_pixels'])!=bool(r['label']):
        raise ValueError('mask/label')
    return r,hist


def compute(rows,name):
    # Histograms stored per sample for split-safe aggregation.
    result=[]
    hist=[]
    with ThreadPoolExecutor(5) as pool:
        for r,h in pool.map(features,rows,buffersize=12) if sys.version_info>=(3,14) else pool.map(features,rows):
            result.append(r)
            hist.append(h)
    df=pd.DataFrame(result)
    if not df.sample_id.is_unique:
        raise ValueError('id collision')
    np.save(OUT/(name+'_hist.npy'),np.asarray(hist,dtype='uint32'))
    save(df,OUT/(name+'_audit.csv'))
    print(name,len(df),flush=True)


def row(p,ds,g,scene,split,label,orig,provenance,reason='NA'):
    return dict(sample_id=ds+'_'+p.stem,dataset=ds,image_path=p.as_posix(),label=label,
                original_id=orig,group_id=g,scene_id=scene,split=split,variant='BASE',
                transformation='NA',degradation='NA',degradation_level='NA',
                annotation_status='excluded' if reason!='NA' else 'validated',
                exclusion_reason=reason,provenance=provenance)


def comofod(old):
    meta={l[:3]:l[4:] for l in (CO/'readme.txt').read_text().splitlines() if re.match(r'^\d{3} ',l)}
    versions=['BASE']+[a+str(j) for a in ['BC','CA','CR','IB','JC','NA'] for j in range(1,10 if a=='JC' else 4)]
    for i in range(1,201):
        k=f'{i:03d}'
        files=sorted(CO.glob(k+'_*'))
        if len(files)!=52:
            raise ValueError(k)
        b=cv2.imread(str(CO/(k+'_B.png')),-1)
        color=cv2.imread(str(CO/(k+'_M.png')),-1)
        if color.shape[:2]!=(512,512) or not color.any():
            raise ValueError(k)
        hist=old.loc['C'+k]
        m=None if i==99 else binary(b[:,:,:3] if b.ndim==3 else b,(512,512))
        ann=annotation('C'+k,m) if m is not None else {}
        for v in versions:
            for y in (0,1):
                p=CO/(k+'_'+'OF'[y]+('' if v=='BASE' else '_'+v)+('.jpg' if v.startswith('JC') else '.png'))
                split=hist.split
                if split=='test' and v!='BASE':
                    split='robustness'
                r=row(p,'CoMoFoD','C'+k,hist.scene,split,y,k+'_O','CoMoFoD_small_v2',
                      'C099_B_nonbinary' if i==99 else 'NA')
                r.update(variant=v,transformation=hist['transform'] if y else 'NA',
                         geometry=meta.get(k,'NA') if y else 'NA')
                if v!='BASE':
                    r.update(degradation=v[:2],degradation_level=v[2:])
                if y:
                    r.update(ann)
                yield r,m if y else None


def coverage(old):
    log=[]
    for i in range(1,101):
        key=f'V{i:03d}'
        paths=[CV/(f'image/{i}{t}.tif') for t in ('','t')]+[CV/f'mask/{i}{t}.tif' for t in ('copy','forged','paste')]
        record={'group':key}
        for tag,p in zip(['auth','fake','copy','forged','paste'],paths):
            with Image.open(p) as im:
                im.load()
                record[tag]=f'{im.width}x{im.height}'
                record[tag+'_orientation']=im.getexif().get(274,'absent')
                record[tag+'_exif_tags']=len(im.getexif())
                record[tag+'_sha256']=sha(p)
        a,b,s,d,t=[cv2.imread(str(p),0) for p in paths]
        hist=old.loc[key]
        ok=s.shape==d.shape==b.shape
        reason='NA' if ok else 'mask_grid_mismatch'
        ann={}
        m=None
        if ok:
            s,d=[binary(x,b.shape) for x in [s,d]]
            m=s|d
            ann=annotation(key,m,s,d)
            if a.shape==b.shape:
                delta=cv2.absdiff(a,b)
                for tag,zone in [('source',s),('destination',d),('background',1-m)]:
                    record[tag+'_delta']=delta[zone>0].mean()
                record['changed_energy_inside']=delta[d>0].sum()/max(1,delta.sum())
        if ok!=(hist.split=='external'):
            raise ValueError(key)
        record['reason']=reason
        log.append(record)
        for y in [0,1]:
            r=row(paths[y],'COVERAGE',key,hist.scene,hist.split,y,str(i),'Wen COVERAGE local',reason)
            if y:
                r.update(ann,transformation=hist['transform'])
            yield r,m if y else None
    save(pd.DataFrame(log),AUD/'coverage_pairs.csv')


if __name__=='__main__':
    prepare()
    old=pd.read_csv(INDEX).drop_duplicates('group').set_index('group')
    compute(coverage(old),'coverage')
    compute(comofod(old),'comofod')

"""Extract the allowlist only, preserving original encoded bytes and raw three-color masks."""
from audit_v2 import CA, AUD, prepare, save, row, features, compute, annotation, sha
from pathlib import Path as P
import cv2, numpy as np, pandas as pd
import json, re, zipfile, tarfile, hashlib
from collections import defaultdict
from PIL import Image


def pairs(folder=CA):
    pos,neg,unique=[(folder/(s+'.ids')).read_text().splitlines() for s in
                    ['positive_samples','negative_samples','negative_samples.unique']]
    if len(pos)!=1313 or len(set(pos))!=1313 or len(neg)!=len(pos) or len(unique)!=991 or set(neg)!=set(unique):
        raise ValueError('BusterNet identifiers')
    for p,n in zip(pos,neg):
        if not re.fullmatch(r'Au_[a-z]{3}_\d{5}',n) or not re.fullmatch(r'Tp_S_\w+',p):
            raise ValueError((p,n))
        if p.split('_')[5:7]!=[n[3:].replace('_','')]*2:
            raise ValueError((p,n))
    return dict(zip(pos,neg))


def put(path,raw):
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():
        if path.read_bytes()!=raw:
            raise ValueError('conflicting file '+str(path))
    else:
        tmp=path.with_suffix(path.suffix+'.part')
        tmp.write_bytes(raw)
        tmp.rename(path)


def extract(mapping):
    files=defaultdict(list)
    allowed=set(mapping)|set(mapping.values())
    selected={}
    with zipfile.ZipFile(CA/'CASIA2.0_revised.zip') as zipf:
        for entry in zipf.infolist():
            p=P(entry.filename)
            if p.stem in allowed and p.parent.name==p.stem[:2] and p.suffix.lower() in ('.png','.tif','.jpg','.bmp','.jpeg'):
                files[p.stem].append(entry)
        for k,names in files.items():
            if len(names)!=1 or names[0].file_size>20_000_000:
                continue
            path=CA/'images'/P(names[0].filename).name
            put(path,zipf.read(names[0]))
            selected[k]=path
    masks=set()
    with tarfile.open(CA/'GT_Mask.tar.gz','r:gz') as tar:
        for entry in tar:
            p=P(entry.name)
            if not entry.isfile():
                continue
            if p.stem not in mapping or p.stem in masks or p.suffix!='.png' or entry.size>5_000_000:
                raise ValueError(entry.name)
            put(CA/'GT_Mask'/p.name,tar.extractfile(entry).read())
            masks.add(p.stem)
    if masks!=set(mapping):
        raise ValueError('incomplete mask list')
    return selected


def decode_mask(raw):
    # OpenCV BGR planes: pristine, source, destination as verified by paired differences.
    if raw.ndim!=3 or raw.shape[2]!=3 or not np.all((raw==0)|(raw==255)) or not np.all(raw.sum(2)==255):
        raise ValueError('non_one_hot')
    s=(raw[:,:,1]==255).astype('uint8')
    d=(raw[:,:,2]==255).astype('uint8')
    if not s.any() or not d.any():
        raise ValueError('empty_region')
    return s,d


def check(p,n,files):
    r=dict(positive=p,parent=n,reason='NA')
    if p not in files or n not in files:
        return dict(r,reason='id_missing_or_ambiguous')
    for key in [p,n]:
        with Image.open(files[key]) as im:
            if im.getexif().get(274,1)!=1:
                return dict(r,reason='orientation')
    a,b=[cv2.imread(str(files[k]),1) for k in [n,p]]
    mask=CA/'GT_Mask'/(p+'.png')
    s,d=decode_mask(cv2.imread(str(mask),-1))
    if a is not None and b is not None and a.shape!=b.shape and a.shape[:2]==b.shape[:2][::-1] and b.shape[:2]==s.shape:
        # Only rotate a temporary copy of the parent for the alignment diagnostic.
        options=[np.rot90(a,k).copy() for k in (1,3)]
        errors=[cv2.absdiff(x,b).max(2)[(s|d)==0].mean() for x in options]
        if min(errors)<5 and max(errors)>4*min(errors):
            a=options[int(np.argmin(errors))]
            r['parent_rotation_ccw']=90 if errors[0]<errors[1] else 270
    if a is None or b is None or a.shape!=b.shape or a.shape[:2]!=s.shape:
        return dict(r,reason='shape_or_decode')
    delta=cv2.absdiff(a,b).max(2)
    bg=(s|d)==0
    r.update(src_delta=delta[s>0].mean(),dst_delta=delta[d>0].mean(),bg_delta=delta[bg].mean(),
             raw_mask_sha256=sha(mask),changed_fraction=(delta>0).mean(),
             energy_in_dst=delta[d>0].sum()/max(1,delta.sum()))
    if r['dst_delta']<=max(3*r['bg_delta'],3*r['src_delta']) or r['bg_delta']>10 or not delta.any():
        r['reason']='ambiguous_target'
    return r


def rows(log,files):
    done=set()
    for record in log:
        if record['reason']!='NA':
            continue
        p,n=record['positive'],record['parent']
        g='CASIA_'+n
        for key in [n,p]:
            if key in done:
                continue
            done.add(key)
            r=row(files[key],'CASIA_CMFD',g,g,'train',int(key==p),n,'BusterNet GT_Mask + Pham revised')
            m=None
            if key==p:
                s,d=decode_mask(cv2.imread(str(CA/'GT_Mask'/(p+'.png')),-1))
                m=s|d
                r.update(annotation(p,m,s,d))
            yield r,m


if __name__=='__main__':
    prepare()
    mapping=pairs()
    files=extract(mapping)
    print('IDs found',len(files),flush=True)
    log=[check(p,n,files) for p,n in mapping.items()]
    audit=pd.DataFrame(log)
    save(audit,AUD/'casia_pairs.csv')
    print(audit.reason.value_counts(),audit.describe(),flush=True)
    if (audit.reason=='NA').sum()<1000:
        raise RuntimeError('Inspect raw annotation semantics')
    compute(rows(log,files),'casia')
    save(pd.DataFrame([dict(name=p.name,size=p.stat().st_size,sha256=sha(p)) for p in sorted(CA.iterdir()) if p.is_file()]),AUD/'downloads.csv')

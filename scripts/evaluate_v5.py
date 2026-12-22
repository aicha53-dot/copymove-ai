"""Single external pass after all folds are sealed. No threshold search."""
import json
import time
import cv2
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from src.dataset_v5 import manifest,native,sha,require
from src.forensic_v3 import load_model
from src.infer_v3 import infer_rgb
from src.sift_detector import predict
from scripts.train_v5 import OUT,SIFT,PROTOCOL

def main():
    frozen = OUT/'frozen.json'
    digest = sha(frozen)
    lock = json.loads(frozen.read_text())
    v4 = json.loads(Path('results/evaluation_v4/frozen_protocol.json').read_text(encoding='utf8'))
    require(lock['sift']==sha(SIFT)==v4['models']['M1']['config_sha256'],'SIFT drift')
    require(lock['protocol']==sha(PROTOCOL) and lock['manifest_lock']==sha('results/scene_v5/sha256.json'),'protocol drift')
    for p,h in lock['code'].items():
        require(sha(p)==h,p)
    runs = {(r['config']['fold'],r['config']['model']):r for r in lock['runs']}
    require(len(runs)==6 and len(lock['runs'])==6,'incomplete lock')
    cv2.setNumThreads(4)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    sift = json.loads(SIFT.read_text())
    nets = {}
    for key,r in runs.items():
        require(sha(r['path'])==r['sha256'],'checkpoint drift')
        net,c,t = load_model(r['path'],'cuda')
        require(c==r['config'] and t==r['thresholds'] and c['similarity']==(key[1]=='M4'),'checkpoint mismatch')
        nets[key] = net.to(memory_format=torch.channels_last),c,t
    frames = {k:manifest(k,'outer') for k in (1,2,3)}
    full = pd.concat(frames.values())
    require(len(full)==306 and full.sample_id.is_unique and full.scene_id.nunique()==19,'outer coverage')
    dest = OUT/'evaluation'
    dest.mkdir()
    (dest/'seal.json').write_text(json.dumps(dict(frozen=digest,script=sha(__file__),
        sift_source=sha('src/sift_detector.py'),sift_config=sift,opencv_threads=cv2.getNumThreads()),indent=2))
    start = time.perf_counter()
    dummy = np.random.default_rng(42).integers(0,256,(512,512,3),dtype=np.uint8)
    predict(dummy,sift)
    for model in nets.values():
        infer_rgb(dummy,*model)
    for k,frame in frames.items():
        rows = []
        for r in frame.itertuples():
            rgb,m = native(r)
            truth = m.astype(bool)
            for tag in ['SIFT','M2','M4']:
                if tag!='SIFT':
                    torch.cuda.synchronize()
                tick = time.perf_counter()
                if tag=='SIFT':
                    score,pred,b,_ = predict(rgb,sift)
                else:
                    score,pred,b,prob = infer_rgb(rgb,*nets[k,tag])
                    torch.cuda.synchronize()
                ms = (time.perf_counter()-tick)*1000
                require(np.isfinite(score) and b.shape==truth.shape and b.max()<=1,'invalid prediction')
                if tag!='SIFT':
                    require(np.isfinite(prob).all(),'nonfinite map')
                b = b.astype(bool)
                tp,fp,fn = int((b&truth).sum()),int((b&~truth).sum()),int((~b&truth).sum())
                dice = 2*tp/(2*tp+fp+fn) if r.label else np.nan
                iou = tp/(tp+fp+fn) if r.label else np.nan
                rows.append(dict(fold=k,model=tag,sample_id=r.sample_id,scene_id=r.scene_id,group_id=r.group_id,
                    label=r.label,score=score,pred=pred,area=b.mean(),ptp=tp,pfp=fp,pfn=fn,
                    dice=dice,iou=iou,gated=dice*pred,ms=ms))
        pd.DataFrame(rows).to_csv(dest/f'fold{k}.csv',index=False)
        print('fold',k,len(rows),'predictions',flush=True)
    require(sha(frozen)==digest,'modified lock')
    (dest/'complete.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,
        hashes=[sha(dest/f'fold{k}.csv') for k in frames]),indent=2))

if __name__=='__main__':
    main()


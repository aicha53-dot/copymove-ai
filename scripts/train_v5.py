"""Six fresh fits. Only fit and calibration manifests are read here."""
import json
import time
import math
import platform
import random
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from src.dataset_v5 import manifest,cache,sha,require,ROOT,LOCK
from src.forensic_v3 import ForensicNet,loss

OUT = Path('results/training_v5')
PROTOCOL = Path('docs/finalisation/EXPERIMENTAL_PROTOCOL_V5.md')
SIFT = Path('models/sift_config.json')
CFG = dict(mode='median',size=256,seed=42,batch=8,lr=.0003,weight_decay=.01,
           optimizer='AdamW',epochs=8,scheduler='cosine per update',patience=3,min_delta=.001,
           minimum_epochs=4,flip=.5,kind='dice',classification_weight=.5,precision='FP32')
def dump(p,data):
    p.write_text(json.dumps(data,allow_nan=False,indent=2),encoding='utf8')

def init(sim):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    return ForensicNet(sim)

def terms(output,y,v,label):
    logits,s = output
    require(logits.shape==y.shape and s.shape==label.shape,'output dimensions')
    total = loss(output,y,v,label,'dice',1.,.5)
    with torch.no_grad():
        b = F.binary_cross_entropy_with_logits(logits,y)
        c = F.binary_cross_entropy_with_logits(s,label.float())
        loc = total.detach()-b-.5*c
    return total,torch.stack([total.detach(),b,c,loc])

def metrics(d,scores,maps,gt,images,pixels):
    # CoMoFoD native grids. Each scene receives the same weight in each class.
    y = d.label.values
    weights = 1/d.groupby(['scene_id','label']).label.transform('size').values/d.scene_id.nunique()
    cls = []
    for t in images:
        pred = scores>=t
        recall = float(weights[y==1]@pred[y==1])
        fpr = float(weights[y==0]@pred[y==0])
        cls.append(dict(image=t,recall=recall,fpr=fpr,balanced=(1+recall-fpr)/2))
    ans = []
    for t in pixels:
        m = maps>=t
        n = m.sum((1,2))
        tp = (m&gt).sum((1,2))
        dice = float(weights[y==1]@(2*tp[y==1]/(n[y==1]+gt[y==1].sum((1,2)))))
        area = float(weights[y==0]@n[y==0]/512**2)
        for c in cls:
            ans.append(dict(**c,pixel=t,dice=dice,area=area,J=.5*(c['balanced']+dice)-.2*area))
    return pd.DataFrame(ans)

def choose(grid):
    ok = grid[(grid.fpr<=.25+1e-12)&(grid.recall>=.50-1e-12)].copy()
    if ok.empty:
        return [.5,.5],False
    ok['dist'] = ((ok.image-.5).abs()+(ok.pixel-.5).abs()).round(8)
    row = ok[ok.J>=ok.J.max()-1e-6].sort_values(['fpr','area','dist','image','pixel']).iloc[0]
    return [float(row.image),float(row.pixel)],True

def inputs(x,y,ids,flips=None):
    a,b = x[ids].float()/255,y[ids].float()
    if flips is not None:
        a,b = [torch.where(flips,z.flip(-1),z) for z in (a,b)]
    return a.contiguous(memory_format=torch.channels_last),b,torch.ones_like(b)

def aggregate(logs):
    z = torch.stack(logs).cpu().numpy()
    require(np.isfinite(z).all(),'nonfinite losses')
    return dict(zip(['loss','pixel_bce','image_bce','dice_loss'],z.mean(0).astype(float)))

@torch.inference_mode()
def evaluate(net,data):
    net.eval()
    x,y,labels,_ = data
    logs,scores,maps = [],[],[]
    for j in range(0,len(x),8):
        ids = slice(j,j+8)
        a,b,v = inputs(x,y,ids)
        out = net(a,v)
        logs.append(terms(out,b,v,labels[ids])[1])
        scores.extend(out[1].sigmoid().cpu().numpy())
        maps.extend(cv2.resize(m,(512,512),interpolation=cv2.INTER_LINEAR)
                    for m in out[0].sigmoid()[:,0].cpu().numpy())
    return aggregate(logs),np.array(scores),np.array(maps)

def run(k,tag,train,cal,d,start):
    folder = OUT/f'{tag}_fold{k}'
    folder.mkdir()
    cfg = dict(**CFG,tag=folder.name,fold=k,similarity=tag=='M4',model=tag,
               manifests={r:LOCK[(ROOT/f'fold{k}_{r}.csv').as_posix()] for r in ['fit','calibration']})
    net = init(cfg['similarity']).to('cuda',memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(),lr=CFG['lr'],weight_decay=.01)
    x,y,labels,_ = train
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,8*math.ceil(len(x)/8))
    best,wait,hist = float('inf'),0,[]
    torch.cuda.reset_peak_memory_stats()
    tick = time.perf_counter()
    for epoch in range(1,9):
        require(time.perf_counter()-start<1800,'30 min budget')
        ts = time.perf_counter()
        net.train()
        logs = []
        gen = torch.Generator().manual_seed(42+epoch)
        order = torch.randperm(len(x),generator=gen).cuda()
        for ids in order.split(8):
            flip = (torch.rand((len(ids),1,1,1),generator=gen)<.5).cuda()
            a,b,v = inputs(x,y,ids,flip)
            opt.zero_grad(set_to_none=True)
            cost,values = terms(net(a,v),b,v,labels[ids])
            require(torch.isfinite(cost).item(),'nonfinite training loss')
            cost.backward()
            opt.step()
            schedule.step()
            logs.append(values)
        tr = aggregate(logs)
        train_seconds = time.perf_counter()-ts
        val,scores,maps = evaluate(net,cal)
        m = metrics(d,scores,maps,cal[-1],[.5],[.5]).iloc[0].to_dict()
        hist.append(dict(epoch=epoch,**tr,**{'val_'+n:q for n,q in val.items()},**m,
                         lr_end=opt.param_groups[0]['lr'],train_seconds=train_seconds,
                         seconds=time.perf_counter()-ts))
        pd.DataFrame(hist).to_csv(folder/'history.csv',index=False)
        print(folder.name,epoch,round(tr['loss'],4),round(val['loss'],4),flush=True)
        if best-val['loss']>=.001:
            best=val['loss']
            best_epoch=epoch
            wait=0
            selected={n:w.detach().cpu().clone() for n,w in net.state_dict().items()}
        else:
            wait+=1
        if epoch>=4 and wait>=3:
            break
    net.load_state_dict(selected)
    val,scores,maps = evaluate(net,cal)
    grid = metrics(d,scores,maps,cal[-1],[i/100 for i in range(10,91,5)],[i/100 for i in range(20,91,5)])
    grid.to_csv(folder/'grid.csv',index=False)
    th,ok = choose(grid)
    old = [.55,.8] if tag=='M2' else [.2,.8]
    comparisons = []
    for name,(it,pt) in [('selected',th),('fixed',[.5,.5]),('historical',old)]:
        row = grid[(grid.image==it)&(grid.pixel==pt)].iloc[0].to_dict()
        comparisons.append(dict(rule=name,**row))
    pd.DataFrame(comparisons).to_csv(folder/'calibration.csv',index=False)
    d[['sample_id','scene_id','label']].assign(score=scores).to_csv(folder/'scores.csv',index=False)
    ck = folder/'best.pt'
    torch.save(dict(config=cfg,epoch=best_epoch,thresholds=th,weights=selected),ck)
    info = dict(config=cfg,best_epoch=best_epoch,best_loss=best,epochs=epoch,admissible=ok,
                thresholds=th,stop='patience' if wait>=3 else 'budget',sha256=sha(ck),
                path=ck.as_posix(),seconds=time.perf_counter()-tick,
                peak_MiB=torch.cuda.max_memory_allocated()/2**20)
    dump(folder/'status.json',info)
    print(folder.name,'selected',best_epoch,th,ok,flush=True)
    return info

def main():
    start = time.perf_counter()
    require(torch.cuda.is_available(),'CUDA unavailable')
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    OUT.mkdir()
    env = dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),opencv=cv2.__version__,
               python=platform.python_version(),protocol=sha(PROTOCOL),sift=sha(SIFT),
               manifest_lock=sha('results/scene_v5/sha256.json'),
               code={p:sha(p) for p in ['scripts/train_v5.py','src/dataset_v5.py','src/forensic_v3.py','src/dataset_v2.py','src/infer_v3.py']})
    dump(OUT/'environment.json',env)
    runs = []
    for k in (1,2,3):
        d = manifest(k,'calibration')
        train = cache(manifest(k,'fit'))
        cal = cache(d)
        for tag in ('M2','M4'):
            runs.append(run(k,tag,train,cal,d,start))
        del train,cal
    elapsed = time.perf_counter()-start
    require(elapsed<1800,'budget exceeded')
    dump(OUT/'frozen.json',dict(**env,runs=runs,seconds=elapsed))
    print('FROZEN',elapsed,flush=True)

if __name__=='__main__':
    main()


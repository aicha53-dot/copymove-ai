"""Run from root with .venv-gpu/Scripts/python.exe -B scripts/train_v3.py."""
import os
os.environ.setdefault('OPENCV_LOG_LEVEL','ERROR')
import sys, json, time, traceback, argparse, random, hashlib
from pathlib import Path as P
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(P(__file__).resolve().parents[1]))
import cv2,numpy as np,pandas as pd,torch
from torch.nn import functional as F
from src.dataset_v2 import transform
from src.forensic_v3 import ForensicNet,loss,load_model
from src.metrics_v3 import choose,details,summarize

C=json.loads(P('configs/training_v3/protocol.json').read_text())
ROOT=P('results/training_v3')/C['version']
DATA=P('data/processed/v2')
LOCK=json.loads((ROOT/'manifests.json').read_text())
GRID=C['thresholds']
cv2.setNumThreads(1)


def sha(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def dump(path,obj):
    tmp=path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=str))
    tmp.replace(path)


def checkpoint(path,obj):
    tmp=path.with_suffix('.pt.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)


def guard(df,split):
    if df.empty or set(df.split)!={split} or split not in ('train','val') or not df.dataset.eq('CoMoFoD').all():
        raise ValueError('Only CoMoFoD development data permitted')
    if not df.annotation_status.eq('validated').all() or not df.label.isin([0,1]).all():
        raise ValueError('Invalid annotations')
    return df.reset_index(drop=True)


def manifest(name):
    if name not in ['experiment_A.csv','val.csv','comofod_v2.csv']:
        raise ValueError('Restricted manifest')
    path=DATA/name
    if sha(path)!=LOCK[name]:
        raise ValueError('Manifest drift')
    df=pd.read_csv(path,keep_default_na=False)
    if name=='comofod_v2.csv':
        df=df[(df.split=='val')&(df.variant!='BASE')]
    return guard(df,'train' if name.startswith('experiment') else 'val')


def subset(n):
    df=manifest('experiment_A.csv')
    if n:
        groups=random.Random(42).sample(sorted(df.group_id.unique()),n)
        df=df[(df.group_id.isin(groups)) & df.variant.eq('BASE')]
    return df.reset_index(drop=True)


def cache(rows,mode,size,split):
    rows=guard(rows,split)
    def one(r):
        x=cv2.cvtColor(cv2.imread(r.image_path),cv2.COLOR_BGR2RGB)
        y=cv2.imread(r.mask_union_path,0)
        if y.shape!=(512,512) or x.shape[:2]!=y.shape or bool(y.any())!=bool(r.label):
            raise ValueError(r.sample_id)
        a,b,v=transform(x,y,mode,size)
        return (a*255).round().byte(),b.byte(),y
    n=len(rows)
    x=torch.empty((n,3,size,size),device='cuda',dtype=torch.uint8)
    y=torch.empty((n,1,size,size),device='cuda',dtype=torch.uint8)
    gt=[]
    with ThreadPoolExecutor(5) as pool:
        for i,(a,b,m) in enumerate(pool.map(one,rows.itertuples())):
            x[i].copy_(a)
            y[i].copy_(b)
            if split=='val':
                gt.append(m)
    return x,y,torch.tensor(rows.label.values,device='cuda'),np.stack(gt) if gt else None


@torch.inference_mode()
def evaluate(net,rows,values,fixed=None,training=False):
    if not training:
        guard(rows,'val')
    net.eval()
    x,y,labels,gt=values
    stats=[]
    scores=[]
    thresholds=torch.tensor(GRID,device='cuda')
    for i in range(0,len(x),8):
        a=x[i:i+8].float()/255
        logits,s=net(a,torch.ones_like(a[:,:1]))
        scores.append(s.sigmoid().cpu().numpy())
        prob=F.interpolate(logits.sigmoid(),size=(512,512),mode='bilinear',align_corners=False)[:,0]
        target=torch.as_tensor(gt[i:i+8],device='cuda').bool()
        tp=[];fp=[]
        for t in thresholds:
            z=prob>=t
            tp.append((z&target).sum((1,2)))
            fp.append((z&~target).sum((1,2)))
        tp=torch.stack(tp)
        stats.append(torch.stack([tp,torch.stack(fp),target.sum((1,2))-tp],2).cpu().numpy())
    stats=np.concatenate(stats,1)
    scores=np.concatenate(scores)
    th=fixed or choose(rows.label,scores,stats,GRID)
    pred=details(rows,scores,stats,GRID,th)
    return summarize(pred),pred,th


def restore(path,net,opt,scheduler):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    net.load_state_dict(ck['weights'])
    opt.load_state_dict(ck['optimizer'])
    scheduler.load_state_dict(ck['scheduler'])
    torch.set_rng_state(ck['rng'])
    return ck


def run(tag,model='M2',kind='dice',mode='rgb',size=256,stage='pilot',seed=42,shared=None):
    spec=C['models'][model]
    if spec['family']!='A':
        raise PermissionError('CASIA rights not established')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    folder=ROOT/tag
    folder.mkdir(parents=True,exist_ok=True)
    epochs={'pilot':C['pilot_epochs'],'diagnostic':10,'main':C['epochs']}[stage]
    config=dict(tag=tag,stage=stage,model=model,similarity=spec['similarity'],seed=seed,kind=kind,mode=mode,
                size=size,epochs=epochs,protocol=C,manifest=LOCK['experiment_A.csv'],validation=LOCK['val.csv'])
    state=folder/'status.json'
    if state.exists():
        old=json.loads(state.read_text())
        if old['config']!=config:
            raise ValueError('Run ID in use')
        if old['status']=='complete':
            return old
    start=time.perf_counter()
    meta=dict(config=config,status='running',torch=str(torch.__version__),cuda=torch.version.cuda,
              gpu=torch.cuda.get_device_name(),python=sys.version,numpy=np.__version__,pandas=pd.__version__,
              opencv=cv2.__version__,sources={p:sha(P(p)) for p in ['scripts/train_v3.py','src/forensic_v3.py','src/metrics_v3.py','src/dataset_v2.py']})
    dump(state,meta)
    try:
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(seed)
        torch.backends.cudnn.allow_tf32=True
        torch.backends.cudnn.deterministic=True
        torch.set_num_threads(1)
        diag=stage=='diagnostic'
        train=subset(4 if diag else C['pilot_pairs'] if stage=='pilot' else 0)
        val=train if diag else manifest('val.csv')
        if not diag and set(train.scene_id)&set(val.scene_id):
            raise ValueError('overlap')
        train.sample_id.to_csv(folder/'selection.csv',index=False)
        if shared is None:
            trainval=cache(train,mode,size,'train')
            valval=cache(val,mode,size,'val') if not diag else (*trainval[:3],np.stack([cv2.imread(p,0) for p in train.mask_union_path]))
        else:
            trainval,valval=shared
        x,y,labels,_=trainval
        fraction=float(y.float().mean())
        weight=((1-fraction)/fraction)**.5
        net=ForensicNet(spec['similarity']).cuda().to(memory_format=torch.channels_last)
        opt=torch.optim.AdamW(net.parameters(),lr=C['lr'],weight_decay=C['weight_decay'])
        steps=10 if diag else (len(train)+7)//8
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps*epochs)
        meta.update(parameters=sum(p.numel() for p in net.parameters()),rows=len(train),groups=int(train.group_id.nunique()),
                    scenes=int(train.scene_id.nunique()),pos_weight=weight if kind=='weighted' else 1.,
                    fraction=fraction,selection_hash=sha(folder/'selection.csv'))
        hist=[];best=-1e9;wait=0
        if (folder/'last.pt').exists():
            ck=restore(folder/'last.pt',net,opt,scheduler)
            if ck['config']!=config:
                raise ValueError('resume mismatch')
            hist,best,wait=ck['history'],ck['best'],ck['wait']
        print('START',tag,len(train),steps,flush=True)
        for epoch in range(len(hist)+1,epochs+1):
            tick=time.perf_counter()
            net.train()
            order=torch.arange(8).repeat(10) if diag else torch.randperm(len(train),generator=torch.Generator().manual_seed(seed+epoch))
            losses=[]
            for j,index in enumerate(order.split(8)):
                idx=index.cuda()
                a=x[idx].float()/255
                b=y[idx].float()
                if not diag:
                    flip=(torch.rand(len(idx),1,1,1,generator=torch.Generator().manual_seed(seed+epoch*10000+j))<.5).cuda()
                    a,b=[torch.where(flip,t.flip(-1),t) for t in [a,b]]
                v=torch.ones_like(b)
                opt.zero_grad(set_to_none=True)
                pred=net(a.contiguous(memory_format=torch.channels_last),v)
                cost=loss(pred,b,v,labels[idx],kind,weight,C['classification_weight'])
                cost.backward()
                norm=torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
                if not torch.isfinite(cost) or (j==0 and norm.item()==0):
                    raise FloatingPointError('loss/gradient')
                opt.step()
                scheduler.step()
                losses.append(cost.item())
            metrics,frame,th=evaluate(net,val,valval,training=diag)
            now=float(metrics['objective'])
            row=dict(epoch=epoch,updates=epoch*steps,images_seen=epoch*len(order),loss=float(np.mean(losses)),
                     lr=opt.param_groups[0]['lr'],image_threshold=th[0],pixel_threshold=th[1],
                     seconds=time.perf_counter()-tick,peak_mb=torch.cuda.max_memory_allocated()/2**20,**metrics)
            hist.append(row)
            payload=dict(config=config,weights=net.state_dict(),epoch=epoch,thresholds=th)
            if now>best:
                best=now
                wait=0
                checkpoint(folder/'best.pt',payload)
                frame.to_csv(folder/('train_diagnostic.csv' if diag else 'validation.csv'),index=False)
            else:
                wait+=1
            checkpoint(folder/'last.pt',dict(**payload,history=hist,best=best,wait=wait,
                       optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),rng=torch.get_rng_state()))
            pd.DataFrame(hist).to_csv(folder/'history.csv',index=False)
            print(tag,epoch,round(row['loss'],4),round(metrics['f1'],4),round(metrics['dice'],4),round(now,4),round(row['seconds'],1),flush=True)
            if stage=='main' and wait>=C['patience']:
                break
        meta.update(status='complete',elapsed=time.perf_counter()-start,best=max(hist,key=lambda r:r['objective']),
                    updates=hist[-1]['updates'],images_seen=hist[-1]['images_seen'],completed_epochs=len(hist),
                    peak_mb=max(r['peak_mb'] for r in hist),checkpoint_sha256=sha(folder/'best.pt'),
                    stop='budget' if len(hist)==epochs else 'patience')
        dump(state,meta)
        return meta
    except BaseException:
        meta.update(status='failed',trace=traceback.format_exc(),elapsed=time.perf_counter()-start)
        dump(state,meta)
        with (ROOT/'incidents.jsonl').open('a') as f:
            f.write(json.dumps(meta)+'\n')
        raise


def bestof(runs):
    return max(runs,key=lambda x:x['best']['objective'])


def sequence():
    for m in ['M2','M4']:
        run('diagnostic_'+m,m,stage='diagnostic')
    pilots=[run('loss_'+k,kind=k) for k in C['losses']]
    rgb=bestof(pilots)
    k=rgb['config']['kind']
    filters=[rgb]+[run('filter_'+m,kind=k,mode=m) for m in C['preprocessing'][1:]]
    leader=bestof(filters)
    mode=leader['config']['mode']
    high=run('resolution_384',kind=k,mode=mode,size=C['high_resolution'])
    size=bestof([leader,high])['config']['size']
    dump(ROOT/'choices.json',dict(loss=k,mode=mode,size=size))
    trainval=cache(subset(0),mode,size,'train')
    valval=cache(manifest('val.csv'),mode,size,'val')
    runs=[run(m+'_42',m,k,mode,size,'main',42,(trainval,valval)) for m in ['M2','M4']]
    champion=bestof(runs)
    dump(ROOT/'selected.json',champion)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['sequence','pilot','diagnostic','main'],default='sequence')
    parser.add_argument('--model',choices=list(C['models']),default='M2')
    parser.add_argument('--kind',choices=C['losses'],default='dice')
    parser.add_argument('--mode',choices=C['preprocessing'],default='rgb')
    parser.add_argument('--size',type=int,choices=[256,384],default=256)
    parser.add_argument('--seed',type=int,default=42)
    a=parser.parse_args()
    if a.stage=='sequence':
        sequence()
    else:
        run(f'{a.stage}_{a.model}_{a.kind}_{a.mode}_{a.size}_{a.seed}',a.model,a.kind,a.mode,a.size,a.stage,a.seed)

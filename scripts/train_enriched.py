"""Phase 3 continuation for CopyMove Forensic AI. Run from project root.
Preserves V3_01 runs. Only train manifests and CoMoFoD development validation.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_v3 as base
import cv2, numpy as np, pandas as pd, torch
from src.dataset_v2 import transform
from src.forensic_v3 import ForensicNet, loss
from src.pipeline import read_rgb

OUT=Path('results/training_v3/v3_02_enriched')
SIZE=256; SEED=42; BATCH=8; VIEWS=2198; EPOCHS=8; STEPS=275

def check_manifests(family):
    name=f'experiment_{family}.csv'
    path=base.DATA/name
    if base.sha(path)!=base.LOCK[name]: raise ValueError('Manifest drift: '+name)
    df=pd.read_csv(path,keep_default_na=False)
    expected={'CoMoFoD':2198} if family=='A' else {'CoMoFoD':2198,'CASIA_CMFD':1876}
    if df.dataset.value_counts().to_dict()!=expected or not df.split.eq('train').all(): raise ValueError('Train composition')
    if not df.annotation_status.eq('validated').all() or not df.label.isin([0,1]).all() or not df.sample_id.is_unique: raise ValueError('Invalid rows')
    a=base.manifest('experiment_A.csv'); val=base.manifest('val.csv')
    if set(df[df.dataset=='CoMoFoD'].sample_id)!=set(a.sample_id): raise ValueError('A/B drift')
    for key in ('group_id','scene_id','image_sha256','pixel_hash'):
        if set(df[key])&set(val[key]): raise ValueError('Validation overlap: '+key)
    # Locked manifests used for integrity and group exclusion, not images or scoring.
    for fname in ('test.csv','robustness.csv','external.csv','reserve.csv'):
        p=base.DATA/fname
        if base.sha(p)!=base.LOCK[fname]: raise ValueError('Locked manifest drift: '+fname)
        other=pd.read_csv(p,usecols=['group_id','scene_id','image_sha256','pixel_hash'],keep_default_na=False)
        for key in other.columns:
            if set(df[key])&set(other[key]): raise ValueError('Locked split overlap: '+fname+' '+key)
    return df.reset_index(drop=True),val

def load_one(r, jpeg_control=False):
    rgb=read_rgb(Path(r.image_path)); y=cv2.imread(r.mask_union_path,cv2.IMREAD_UNCHANGED)
    if y is None or y.shape!=rgb.shape[:2] or rgb.shape[:2]!=(r.height,r.width) or not np.isin(y,[0,1]).all() or bool(y.any())!=bool(r.label):
        raise ValueError('Invalid image/mask: '+r.sample_id)
    a,b,v=transform(rgb,y,'median',SIZE)
    normal=(a*255).round().byte()
    if jpeg_control:
        ok,encoded=cv2.imencode('.jpg',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,85])
        if not ok: raise ValueError('JPEG encode '+r.sample_id)
        rec=cv2.cvtColor(cv2.imdecode(encoded,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        comp=(transform(rec,y,'median',SIZE)[0]*255).round().byte()
    else: comp=None
    return normal,b.byte(),v.byte(),comp

def cache(df,device,jpeg_control):
    n=len(df); x=torch.empty((n,3,SIZE,SIZE),dtype=torch.uint8,device=device)
    y=torch.empty((n,1,SIZE,SIZE),dtype=torch.uint8,device=device); v=torch.empty_like(y)
    # Keep optional recompressed cache in CPU RAM to limit GPU memory.
    j=torch.empty((n,3,SIZE,SIZE),dtype=torch.uint8) if jpeg_control else None
    with ThreadPoolExecutor(5) as pool:
        for i,(a,b,c,d) in enumerate(pool.map(lambda r:load_one(r,jpeg_control),df.itertuples())):
            x[i].copy_(a); y[i].copy_(b); v[i].copy_(c)
            if j is not None: j[i].copy_(d)
    return x,y,v,torch.tensor(df.label.to_numpy(),device=device),j

def epoch_order(n,epoch):
    if n==VIEWS: return torch.randperm(n,generator=torch.Generator().manual_seed(SEED+epoch))
    start=(epoch-1)*VIEWS; stop=start+VIEWS; pieces=[]
    for cycle in range(start//n,(stop-1)//n+1):
        perm=torch.randperm(n,generator=torch.Generator().manual_seed(SEED+cycle+1))
        pieces.append(perm[max(0,start-cycle*n):min(n,stop-cycle*n)])
    order=torch.cat(pieces)
    assert len(order)==VIEWS
    return order

def run(model, family, df,val, data,valdata,jpeg,rights):
    tag=f'{model}_42'+('_jpeg85' if jpeg else '')
    folder=OUT/tag; folder.mkdir(parents=True,exist_ok=True)
    cfg=dict(tag=tag,stage='main',model=model,similarity=model in ('M4','M5'),seed=SEED,kind='dice',mode='median',size=SIZE,epochs=EPOCHS,
             family=family,manifest=base.LOCK[f'experiment_{family}.csv'],validation=base.LOCK['val.csv'],views_per_epoch=VIEWS,steps_per_epoch=STEPS,batch=BATCH,
             jpeg_control=jpeg,rights_note=rights,script_sha256=base.sha(Path(__file__)),protocol=base.C)
    state=folder/'status.json'
    if state.exists():
        old=json.loads(state.read_text())
        if old['config']!=cfg: raise ValueError('Existing run has different config: '+tag)
        if old['status']=='complete':
            if base.sha(folder/'best.pt')!=old['checkpoint_sha256']: raise ValueError('Checkpoint drift')
            print('Already complete',tag,flush=True); return old
    torch.manual_seed(SEED); torch.backends.cudnn.allow_tf32=True; torch.backends.cudnn.deterministic=True
    torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
    net=ForensicNet(cfg['similarity']).cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=base.C['lr'],weight_decay=base.C['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS*EPOCHS)
    x,y,v,labels,jpeg_data=data; hist=[]; best=-1e9; wait=0
    if (folder/'last.pt').exists():
        ck=base.restore(folder/'last.pt',net,opt,scheduler)
        if ck['config']!=cfg: raise ValueError('Resume configuration differs')
        hist,best,wait=ck['history'],ck['best'],ck['wait']
    df.sample_id.to_csv(folder/'selection.csv',index=False)
    meta=dict(config=cfg,status='running',torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),parameters=sum(p.numel() for p in net.parameters()),rows=len(df),groups=int(df.group_id.nunique()),scenes=int(df.scene_id.nunique()))
    base.dump(state,meta)
    try:
        for epoch in range(len(hist)+1,EPOCHS+1):
            tick=time.perf_counter(); net.train(); order=epoch_order(len(df),epoch); costs=[]
            if len(order.split(BATCH))!=STEPS: raise ValueError('Unexpected step count')
            for j,ix in enumerate(order.split(BATCH)):
                idx=ix.cuda(); a=x[idx].float()/255; b=y[idx].float(); valid=v[idx].float()
                if jpeg:
                    choose=(torch.rand(len(ix),1,1,1,generator=torch.Generator().manual_seed(SEED+1000000+epoch*10000+j))<.5).cuda()
                    a=torch.where(choose,jpeg_data[ix].cuda().float()/255,a)
                flip=(torch.rand(len(ix),1,1,1,generator=torch.Generator().manual_seed(SEED+epoch*10000+j))<.5).cuda()
                a,b,valid=[torch.where(flip,t.flip(-1),t) for t in (a,b,valid)]
                opt.zero_grad(set_to_none=True)
                cost=loss(net(a.contiguous(memory_format=torch.channels_last),valid),b,valid,labels[idx],'dice',1.,base.C['classification_weight'])
                if not torch.isfinite(cost): raise FloatingPointError('Non-finite loss')
                cost.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
                opt.step(); scheduler.step(); costs.append(cost.item())
            metrics,frame,th=base.evaluate(net,val,valdata)
            row=dict(epoch=epoch,updates=epoch*STEPS,images_seen=epoch*VIEWS,loss=float(np.mean(costs)),lr=opt.param_groups[0]['lr'],image_threshold=th[0],pixel_threshold=th[1],seconds=time.perf_counter()-tick,peak_mb=torch.cuda.max_memory_allocated()/2**20,**metrics)
            hist.append(row); payload=dict(config=cfg,weights=net.state_dict(),epoch=epoch,thresholds=th)
            if row['objective']>best:
                best=row['objective']; wait=0; base.checkpoint(folder/'best.pt',payload); frame.to_csv(folder/'validation.csv',index=False)
            else: wait+=1
            base.checkpoint(folder/'last.pt',dict(**payload,history=hist,best=best,wait=wait,optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),rng=torch.get_rng_state()))
            pd.DataFrame(hist).to_csv(folder/'history.csv',index=False)
            print(tag,epoch,'F1',round(row['f1'],4),'Dice',round(row['dice'],4),'objective',round(best,4),flush=True)
            # Equal fixed budget for all main runs, matching historical completed A runs.
        seen=set(); counts=Counter()
        for epoch in range(1,len(hist)+1):
            ids=epoch_order(len(df),epoch).tolist(); seen.update(ids); counts.update(df.iloc[ids].dataset.tolist())
        meta.update(status='complete',elapsed_this_invocation=time.perf_counter()-start,best=max(hist,key=lambda r:r['objective']),updates=hist[-1]['updates'],images_seen=hist[-1]['images_seen'],distinct_images_seen=len(seen),distinct_groups_seen=int(df.iloc[sorted(seen)].group_id.nunique()),views_by_dataset=dict(counts),completed_epochs=len(hist),peak_mb=max(r['peak_mb'] for r in hist),checkpoint_sha256=base.sha(folder/'best.pt'))
        base.dump(state,meta); return meta
    except BaseException as e:
        meta.update(status='failed',error=repr(e)); base.dump(state,meta); raise

def summarize_runs():
    paths=[base.ROOT/m/'status.json' for m in ('M2_42','M4_42')]+sorted(OUT.glob('*/status.json'))
    records=[]; candidates=[]
    for path in paths:
        r=json.loads(path.read_text()); c=r['config']
        if r['status']!='complete': continue
        if base.sha(path.parent/'best.pt')!=r['checkpoint_sha256']: raise ValueError('Checkpoint mismatch: '+str(path))
        records.append(dict(tag=c['tag'],family=c.get('family','A'),jpeg=c.get('jpeg_control',False),**r['best']))
        if not c.get('jpeg_control',False): candidates.append((r,path.parent/'best.pt'))
    OUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(records).to_csv(OUT/'comparison.csv',index=False)
    print(pd.DataFrame(records)[['tag','family','jpeg','accuracy','f1','dice','iou','fpr','objective']].to_string(index=False))
    if {'M2_42','M3_42','M4_42','M5_42'}<=set(r['tag'] for r in records):
        r,path=max(candidates,key=lambda q:q[0]['best']['objective']); ck=torch.load(path,weights_only=True,map_location='cpu')
        frozen=dict(weights=path.as_posix(),sha256=r['checkpoint_sha256'],config=ck['config'],thresholds=ck['thresholds'],min_component=0,postprocessing=False,validation=r['best'],phase4_authorized=False)
        base.dump(OUT/'candidate_provisional.json',frozen)
        print('Provisional winner:',r['config']['tag'],flush=True)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--academic-use-confirmed',action='store_true'); parser.add_argument('--rights-note',default=''); parser.add_argument('--jpeg-control',action='store_true',help='Additional matched A/B controls for both architectures'); parser.add_argument('--preflight',action='store_true'); args=parser.parse_args()
    if not args.academic_use_confirmed or not args.rights_note.strip(): raise SystemExit('Confirm documented academic usage and provide --rights-note before any CASIA processing.')
    if not torch.cuda.is_available(): raise SystemExit('CUDA required')
    torch.set_num_threads(1); cv2.setNumThreads(1)
    df,val=check_manifests('B'); print('B:',df.dataset.value_counts().to_dict(),'validation:',len(val),flush=True)
    if args.preflight:
        for dataset,g in df.groupby('dataset'):
            for label,sub in g.groupby('label'):
                a,b,v,_=load_one(next(sub.itertuples())); print(dataset,label,a.shape,int(b.sum()),int(v.sum()))
        print('Preflight OK'); return
    valdata=base.cache(val,'median',SIZE,'val')
    data=cache(df,'cuda',False)
    for m in ('M3','M5'): run(m,'B',df,val,data,valdata,False,args.rights_note)
    del data; torch.cuda.empty_cache(); summarize_runs()
    if args.jpeg_control:
        for family,models in [('A',('M2','M4')),('B',('M3','M5'))]:
            rows,_=check_manifests(family); data=cache(rows,'cuda',True)
            for m in models: run(m,family,rows,val,data,valdata,True,args.rights_note)
            del data; torch.cuda.empty_cache()
        summarize_runs()
if __name__=='__main__': main()

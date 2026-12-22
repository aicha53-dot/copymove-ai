"""Frozen Phase 4 benchmark. Run from project root, after unittest passes.
No training, threshold search or model selection. Output stays local.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path
from collections import OrderedDict
import cv2, numpy as np, pandas as pd, torch
from torch.nn import functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src import pipeline as pl, sift_detector as sd
from src.forensic_v3 import load_model
from src.infer_v3 import infer_rgb
from src.dataset_v2 import transform
from src.metrics_v3 import pixels, summarize
A=ROOT/'results/training_v3/v3_01'; B=ROOT/'results/training_v3/v3_02_enriched'
DATA=ROOT/'data/processed/v2'; OUT=ROOT/'results/evaluation_v4'; PRIVATE=OUT/'private'
PARTS={'test':('CoMoFoD',48),'robustness':('CoMoFoD',1152),'external':('COVERAGE',182),'reserve':('CASIA_CMFD',326)}
TAGS=['M2_42','M3_42','M4_42','M5_42','M2_42_jpeg85','M3_42_jpeg85','M4_42_jpeg85','M5_42_jpeg85']

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def readj(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def savej(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False,default=str),encoding='utf-8')
def safe(p):
    p=(ROOT/p).resolve()
    if not p.is_relative_to(ROOT):raise ValueError('Path outside project')
    return p

def read_parts(lock):
    frames={}
    for key,(ds,n) in PARTS.items():
        f=DATA/(key+'.csv')
        if sha(f)!=lock[f.name]:raise ValueError('Manifest drift '+key)
        d=pd.read_csv(f,keep_default_na=False)
        if len(d)!=n or not d.dataset.eq(ds).all() or not d.split.eq(key).all() or not d.annotation_status.eq('validated').all() or not d.sample_id.is_unique or not d.label.isin([0,1]).all():raise ValueError('Partition '+key)
        frames[key]=d
    # A and B train and development groups must not intersect locked tests.
    for name in ('experiment_A.csv','experiment_B.csv','val.csv'):
        p=DATA/name
        if sha(p)!=lock[name]:raise ValueError('Development manifest drift '+name)
        d=pd.read_csv(p,keep_default_na=False)
        for key,f in frames.items():
            for col in ('group_id','scene_id','image_sha256','pixel_hash'):
                if set(d[col])&set(f[col]):raise ValueError('Development overlap '+name+' '+key+' '+col)
    return frames

def freeze(device,lock):
    models=OrderedDict(); entries={}
    m,c,dev=pl.load_pipeline(ROOT,torch.device(device))
    models['M0']=lambda rgb:pl.infer(rgb,m,c,dev)[:3]
    entries['M0']={'config':c,'weights':str(Path('models')/c['checkpoint']),'sha256':c['checkpoint_sha256']}
    sc=readj(ROOT/'models/sift_config.json')
    models['M1']=lambda rgb:sd.predict(rgb,sc)[:3]
    entries['M1']={'config':sc,'config_sha256':sha(ROOT/'models/sift_config.json')}
    nets={}
    for tag in TAGS:
        folder=(A if tag in ('M2_42','M4_42') else B)/tag
        p=folder/'best.pt'; s=readj(folder/'status.json')
        if s['status']!='complete' or sha(p)!=s['checkpoint_sha256']:raise ValueError('Incomplete or modified '+tag)
        net,cfg,th=load_model(p,device)
        if cfg!=s['config'] or cfg['tag']!=tag or len(th)!=2:raise ValueError('Configuration '+tag)
        family='B' if tag.startswith(('M3','M5')) else 'A'
        if cfg['manifest']!=lock[f'experiment_{family}.csv'] or cfg['validation']!=lock['val.csv']:raise ValueError('Training manifest '+tag)
        if list(th)!=[s['best']['image_threshold'],s['best']['pixel_threshold']]:raise ValueError('Threshold drift '+tag)
        models[tag]=lambda rgb,net=net,cfg=cfg,th=th:infer_rgb(rgb,net,cfg,th)[:3]
        nets[tag]=(net,cfg,th)
        entries[tag]={'weights':p.relative_to(ROOT).as_posix(),'sha256':sha(p),'config':cfg,'thresholds':list(th),'validation':s['best']}
    candidate=readj(B/'candidate_provisional.json')
    if candidate['config']['tag']!='M4_42' or candidate['sha256']!=entries['M4_42']['sha256'] or candidate['thresholds']!=entries['M4_42']['thresholds']:raise ValueError('Unexpected candidate; stop before testing')
    plan={'primary':'M4_42','secondary_control':'M4_42_jpeg85','selection':'Validation only; JPEG controls not eligible for primary selection. No reselection after tests.', 'manifests':lock,'models':entries,'code':{p:sha(ROOT/p) for p in ['src/infer_v3.py','src/forensic_v3.py','src/pipeline.py','src/dataset_v2.py','src/sift_detector.py','src/metrics_v3.py']},'evaluation_script_sha256':sha(Path(__file__)),'metric':'Raw segmentation independent of image decision; gated Dice/IoU also reported, missed positives get zero in gated metrics.'}
    p=OUT/'frozen_protocol.json'
    if p.exists() and readj(p)!=plan:raise ValueError('Existing phase 4 freeze differs')
    savej(p,plan)
    return models,nets

def load_row(r):
    ip=safe(r.image_path); mp=safe(r.mask_union_path)
    if sha(ip)!=r.image_sha256 or sha(mp)!=r.mask_sha256:raise ValueError('Data digest '+r.sample_id)
    rgb=pl.read_rgb(ip); truth=cv2.imread(str(mp),cv2.IMREAD_UNCHANGED)
    if truth is None or truth.shape!=rgb.shape[:2] or rgb.shape[:2]!=(r.height,r.width) or not np.isin(truth,[0,1]).all() or bool(truth.any())!=bool(r.label):raise ValueError('Annotation '+r.sample_id)
    return rgb,truth.astype(bool)

def row_metrics(r,score,pred,mask,truth,ms):
    mask=np.asarray(mask)>0
    if mask.shape!=truth.shape or not np.isfinite(score) or pred not in (0,1):raise ValueError('Invalid prediction '+r.sample_id)
    tp=int((mask&truth).sum()); fp=int((mask&~truth).sum()); fn=int((~mask&truth).sum())
    m=pixels(tp,fp,fn)
    if not r.label:m={k:np.nan for k in m}
    return dict(sample_id=r.sample_id,group_id=r.group_id,scene_id=r.scene_id,dataset=r.dataset,label=int(r.label),score=float(score),pred=int(pred),area=float(mask.mean()),ptp=tp,pfp=fp,pfn=fn,latency_ms=ms,variant=r.variant,transformation=r.transformation,degradation=r.degradation,degradation_level=r.degradation_level,image_format=r.image_format,region_texture=r.region_texture,mask_area_ratio=r.mask_area_ratio,**m,gated_dice=m['dice']*pred,gated_iou=m['iou']*pred)

def summary(d):
    r=summarize(d)
    r.update(n=len(d),groups=d.group_id.nunique(),scenes=d.scene_id.nunique(),positive=int(d.label.sum()),gated_dice=d.gated_dice.mean(),gated_iou=d.gated_iou.mean(),latency_mean_ms=d.latency_ms.mean(),latency_median_ms=d.latency_ms.median(),latency_p95_ms=d.latency_ms.quantile(.95))
    return r

def strata(d):
    d=d.copy()
    d['size_bin']=pd.cut(pd.to_numeric(d.mask_area_ratio,errors='coerce'),[-1,.02,.05,1],labels=['<=2%','2-5%','>5%']).astype(str)
    d['texture_bin']=pd.cut(pd.to_numeric(d.region_texture,errors='coerce'),[-1,20,40,256],labels=['<=20','20-40','>40']).astype(str)
    d.loc[d.label==0,['size_bin','texture_bin']]='auth'
    records=[]
    for axis in ['size_bin','texture_bin','transformation','degradation','variant','image_format']:
        for k,g in d.groupby(axis,dropna=False):
            pos=g[g.label==1]; neg=g[g.label==0]
            records.append(dict(axis=axis,value=k,n=len(g),groups=g.group_id.nunique(),positive=len(pos),negative=len(neg),tp=int(pos.pred.sum()),fn=int(len(pos)-pos.pred.sum()),fp=int(neg.pred.sum()),tn=int(len(neg)-neg.pred.sum()),recall=pos.pred.mean(),fpr=neg.pred.mean(),dice=pos.dice.mean(),iou=pos.iou.mean(),gated_dice=pos.gated_dice.mean(),auth_area=neg.area.mean()))
    return records

def explain(rgb,net,cfg):
    """Grad-CAM on final encoder block for image classification logit, not a forensic mask."""
    device=next(net.parameters()).device
    x,_,v=transform(rgb,np.zeros(rgb.shape[:2],np.uint8),cfg['mode'],cfg['size']); saved={}
    def hook(mod,inp,out):saved['a']=out
    h=net.bottom.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            _,score=net(x[None].to(device).requires_grad_(True),v[None].to(device)); a=saved['a']; g=torch.autograd.grad(score.sum(),a)[0]
            cam=(g.mean((2,3),keepdim=True)*a).sum(1,keepdim=True).relu()
            cam=F.interpolate(cam,size=(cfg['size'],cfg['size']),mode='bilinear',align_corners=False)[0,0].detach().cpu().numpy()
        ys,xs=np.where(v[0].numpy()>0); cam=cv2.resize(cam[ys.min():ys.max()+1,xs.min():xs.max()+1],(rgb.shape[1],rgb.shape[0]))
        cam=cam-cam.min(); return cam/max(float(cam.max()),1e-12)
    finally:h.remove()

def examples(part,d,rows,net,cfg,th):
    pos=d[d.label==1]; neg=d[d.label==0]; choices={}
    if len(pos):
        choices.update(best=pos.dice.idxmax(),worst=pos.dice.idxmin(),small=pd.to_numeric(pos.mask_area_ratio).idxmin())
        tex=pd.to_numeric(pos.region_texture,errors='coerce')
        if tex.notna().any():choices['uniform']=tex.idxmin()
        missed=pos[pos.pred==0]
        if len(missed):choices['false_negative']=missed.score.idxmin()
    false=neg[neg.pred==1]
    if len(false):choices['false_positive']=false.score.idxmax()
    elif len(neg):choices['authentic']=neg.score.idxmax()
    ix=rows.set_index('sample_id'); fig,axs=plt.subplots(len(choices),4,figsize=(12,max(3,len(choices)*2.8)),squeeze=False)
    for ax,(kind,i) in zip(axs,choices.items()):
        rr=d.loc[i]; s=ix.loc[rr.sample_id]; r=next(pd.DataFrame([dict(s,sample_id=rr.sample_id)]).itertuples()); rgb,truth=load_row(r)
        score,pred,mask,prob=infer_rgb(rgb,net,cfg,th); cam=explain(rgb,net,cfg)
        for a in ax:a.axis('off')
        ax[0].imshow(rgb); ax[0].set_title(kind+'\n'+rr.sample_id,fontsize=8)
        ax[1].imshow(truth,cmap='gray',vmin=0,vmax=1); ax[1].set_title('Union de référence')
        ax[2].imshow(mask,cmap='gray',vmin=0,vmax=1); ax[2].set_title(f'Masque · score {score:.3f}')
        ax[3].imshow(rgb); ax[3].imshow(cam,cmap='jet',alpha=.45,vmin=0,vmax=1); ax[3].set_title('Grad-CAM classification')
    fig.suptitle(part+' · M4 figé · exemples post-évaluation (non aléatoires)'); fig.tight_layout(); fig.savefig(PRIVATE/(part+'_examples.png'),dpi=110); plt.close(fig)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--tests-passed',action='store_true',help='Confirm local unittest and pip check succeeded'); p.add_argument('--device',choices=['cpu','cuda'],default='cuda'); args=p.parse_args()
    if not args.tests_passed:raise SystemExit('Run unittest and pip check first.')
    if args.device=='cuda' and not torch.cuda.is_available():raise SystemExit('CUDA unavailable')
    if Path.cwd().resolve()!=ROOT:raise SystemExit('Run from project root')
    torch.set_num_threads(1);cv2.setNumThreads(1)
    OUT.mkdir(parents=True,exist_ok=True);PRIVATE.mkdir(exist_ok=True)
    lock=readj(A/'manifests.json'); frames=read_parts(lock); models,nets=freeze(args.device,lock)
    reports=[]; slices=[]
    for part,rows in frames.items():
        records={t:[] for t in models}
        for i,r in enumerate(rows.itertuples(),1):
            rgb,truth=load_row(r)
            for tag,fn in models.items():
                tick=time.perf_counter(); score,pred,mask=fn(rgb); ms=(time.perf_counter()-tick)*1000
                records[tag].append(row_metrics(r,score,int(pred),mask,truth,ms))
            if i%50==0 or i==len(rows):print(part,i,'/',len(rows),flush=True)
        for tag,records_list in records.items():
            d=pd.DataFrame(records_list); d.to_csv(OUT/(part+'_'+tag+'.csv'),index=False)
            reports.append(dict(partition=part,model=tag,**summary(d))); slices.extend(dict(partition=part,model=tag,**s) for s in strata(d))
            if tag=='M4_42':examples(part,d,rows,*nets[tag])
        pd.DataFrame(reports).to_csv(OUT/'summary.csv',index=False);pd.DataFrame(slices).to_csv(OUT/'strata.csv',index=False)
    table=pd.DataFrame(reports); cols=['partition','model','accuracy','f1','dice','iou','fpr','gated_dice']
    print(table[cols].to_string(index=False))
    fig,axs=plt.subplots(2,2,figsize=(15,10),squeeze=False)
    for ax,part in zip(axs.flat,PARTS):
        g=table[table.partition==part].set_index('model')[['f1','dice','iou']];g.plot.bar(ax=ax,ylim=(0,1),rot=45);ax.set_title(part);ax.set_xlabel('')
    fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=120);plt.close(fig)
    savej(OUT/'status.json',{'status':'complete','primary':'M4_42','partition_sizes':{k:len(v) for k,v in frames.items()},'model_count':len(models),'device':args.device,'no_reselection':True,'limitations':['Single seed; historical CoMoFoD and COVERAGE benchmarks previously seen; CASIA reserve independent by manifest controls, not absolute proof.','Grad-CAM is descriptive and does not prove causality or authenticity.','Latency is local sequential inference, not API latency.','JPEG control does not prove removal of format bias.']})
if __name__=='__main__':main()

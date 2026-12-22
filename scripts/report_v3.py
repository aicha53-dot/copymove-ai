"""Development comparisons, with no test manifest accepted."""
from train_v3 import (ROOT,DATA,GRID,C,P,torch,pd,np,cv2,manifest,cache,evaluate,sha,dump,json,load_model)
from src import pipeline as pl, sift_detector as sd
from src.metrics_v3 import pixels,summarize
from src.dataset_v2 import transform
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time

FIG=ROOT/'figures'
FIG.mkdir(exist_ok=True)
PRIVATE=ROOT/'private'
PRIVATE.mkdir(exist_ok=True)
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':9})


def historical():
    val=manifest('val.csv')
    model,cfg,device=pl.load_pipeline(P.cwd(),torch.device('cuda'))
    scfg=json.loads(P('models/sift_config.json').read_text())
    cv2.setRNGSeed(scfg['seed'])
    records={'M0':[],'M1':[]}
    for r in val.itertuples():
        rgb=pl.read_rgb(P(r.image_path))
        truth=cv2.imread(r.mask_union_path,0)>0
        for tag,fn in [('M0',lambda:pl.infer(rgb,model,cfg,device)),('M1',lambda:sd.predict(rgb,scfg))]:
            score,pred,m,_=fn()
            mask=m>0
            tp=(truth&mask).sum()
            fp=(~truth&mask).sum()
            fn=(truth&~mask).sum()
            records[tag].append(dict(sample_id=r.sample_id,group_id=r.group_id,scene_id=r.scene_id,
                 label=r.label,score=float(score),pred=int(pred),area=mask.mean(),ptp=tp,pfp=fp,pfn=fn,
                 **pixels(tp,fp,fn)))
    metrics=[]
    for name,rows in records.items():
        f=pd.DataFrame(rows)
        f.loc[f.label==0,['iou','dice','pixel_precision','pixel_recall']]=np.nan
        f.to_csv(ROOT/(name+'_validation.csv'),index=False)
        metrics.append(dict(tag=name,**summarize(f)))
    pd.DataFrame(metrics).to_csv(ROOT/'historical.csv',index=False)


def stratify(df,tag):
    d=df.copy()
    d['size_bin']=pd.cut(pd.to_numeric(d.mask_area_ratio),[-1,.02,.05,1],labels=['<=2%','2-5%','>5%']).astype(str)
    d['texture_bin']=pd.cut(pd.to_numeric(d.region_texture,errors='coerce'),[-1,20,40,256],labels=['<=20','20-40','>40']).astype(str)
    d.loc[d.label==0,['texture_bin','size_bin']]='auth'
    d['degradation']=d.variant.str.replace(r'\d+$','',regex=True)
    rows=[]
    for key in ['scene_id','group_id','transformation','size_bin','texture_bin','variant','degradation','image_format','dataset']:
        for value,g in d.groupby(key,observed=True):
            pos=g[g.label==1]
            neg=g[g.label==0]
            rows.append(dict(axis=key,value=value,n=len(g),positive=len(pos),tp=int(pos.pred.sum()),
                fp=int(neg.pred.sum()),recall=pos.pred.mean(),fpr=neg.pred.mean(),dice=pos.dice.mean(),
                iou=pos.iou.mean(),auth_area=neg.area.mean(),f1=summarize(g)['f1'] if len(pos)*len(neg) else np.nan))
    pd.DataFrame(rows).to_csv(ROOT/(tag+'_strata.csv'),index=False)


def compile_runs():
    runs=[]
    for path in sorted(ROOT.glob('*/status.json')):
        r=json.loads(path.read_text())
        if r['status']!='complete':
            continue
        cfg=r['config']
        record={k:cfg[k] for k in ('tag','stage','model','kind','mode','size','seed')}
        record.update({k:r[k] for k in ['parameters','rows','groups','updates','images_seen','elapsed','peak_mb','completed_epochs','stop','checkpoint_sha256']})
        record.update({k:v for k,v in r['best'].items() if k not in ('updates','images_seen','peak_mb')})
        runs.append(record)
        if cfg['stage']=='main':
            stratify(pd.read_csv(path.parent/'validation.csv',keep_default_na=False).replace('',np.nan),cfg['tag'])
    runs=pd.DataFrame(runs)
    runs.to_csv(ROOT/'runs.csv',index=False)
    print(runs[['tag','epoch','f1','dice','fpr','objective','elapsed','peak_mb']].to_string(index=False))
    for stage in ['main','pilot','diagnostic']:
        fig,axs=plt.subplots(2,2,figsize=(11,7))
        for r in runs[runs.stage==stage].itertuples():
            h=pd.read_csv(ROOT/r.tag/'history.csv')
            for a,(k,title) in zip(axs.flat,[('loss','Perte train'),('f1','F1 image'),('dice','Dice macro positif'),('objective','Critère composite')]):
                a.plot(h.epoch,h[k],marker='.',label=r.tag)
                a.set(title=title,xlabel='Époque')
                a.grid(alpha=.2)
        fig.suptitle('CoMoFoD · '+stage+(' · 8 images du train' if stage=='diagnostic' else ' · validation BASE (36 images)'))
        fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',ncol=4)
        fig.tight_layout(rect=(0,.09,1,.96))
        fig.savefig(FIG/(stage+'.png'),dpi=135)
        plt.close(fig)
    if (ROOT/'histograms.csv').exists():
        hist=pd.read_csv(ROOT/'histograms.csv',index_col=0)
        ax=(100*hist/hist.sum()).plot(figsize=(10,4))
        ax.set(title='CoMoFoD · 160 vues train à 256 px',xlabel='Niveau de gris',ylabel='Pixels (%)')
        ax.figure.tight_layout()
        ax.figure.savefig(FIG/'filters.png',dpi=135)
        plt.close(ax.figure)


@torch.inference_mode()
def examples(net,cfg,thresholds,frame):
    positive=frame[frame.label==1]
    choices=[positive.dice.idxmax(),positive.dice.idxmin(),positive.mask_area_ratio.astype(float).idxmin(),
             frame[frame.label==0].score.idxmax()]
    fig,axes=plt.subplots(4,3,figsize=(10,12))
    rows=manifest('val.csv')
    for ax,i in zip(axes,choices):
        r=rows.loc[i]
        rgb=pl.read_rgb(P(r.image_path))
        mask=cv2.imread(r.mask_union_path,0)
        x,_,v=transform(rgb,mask,cfg['mode'],cfg['size'])
        logits,score=net(x[None].cuda(),v[None].cuda())
        pred=cv2.resize(logits.sigmoid()[0,0].cpu().numpy(),(512,512))>=thresholds[1]
        for a,im,t in zip(ax,[rgb,mask,pred],[r.sample_id,'Union de référence',f'Prédiction · score {score.sigmoid().item():.3f}']):
            a.imshow(im,cmap='gray',vmin=0 if im.ndim==2 else None,vmax=1 if im.ndim==2 else None)
            a.axis('off')
            a.set_title(t)
    fig.suptitle('CoMoFoD · validation BASE · exemples locaux uniquement')
    fig.tight_layout()
    fig.savefig(PRIVATE/'validation.png',dpi=125)
    plt.close(fig)


def freeze():
    r=json.loads((ROOT/'selected.json').read_text())
    path=ROOT/r['config']['tag']/'best.pt'
    if sha(path)!=r['checkpoint_sha256']:
        raise ValueError('weights changed')
    net,cfg,th=load_model(path,'cuda')
    frozen=dict(weights=path.as_posix(),sha256=sha(path),config=cfg,thresholds=th,
                min_component=0,postprocessing=False,validation=r['best'],phase4_authorized=False)
    out=P('configs/training_v3/frozen_A.json')
    if out.exists() and json.loads(out.read_text())!=frozen:
        raise ValueError('different candidate already frozen')
    dump(out,frozen)
    rows=manifest('val.csv')
    metrics,pred,_=evaluate(net,rows,cache(rows,cfg['mode'],cfg['size'],'val'),th)
    if abs(metrics['objective']-r['best']['objective'])>1e-4:
        raise ValueError('reload mismatch')
    examples(net,cfg,th,pred)
    variants=manifest('comofod_v2.csv')
    if len(variants)!=864 or set(variants.group_id)!=set(rows.group_id):
        raise ValueError('variants')
    metrics,frame,_=evaluate(net,variants,cache(variants,cfg['mode'],cfg['size'],'val'),th)
    frame.to_csv(ROOT/'val_variants.csv',index=False)
    stratify(frame,'val_variants')
    dump(ROOT/'val_variants.json',metrics)


if __name__=='__main__':
    historical()
    compile_runs()
    if (ROOT/'selected.json').exists():
        freeze()

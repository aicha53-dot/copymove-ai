"""Summarize archived V5 predictions; no model execution or threshold search."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from src.dataset_v5 import sha,require,manifest
from src.metrics_v3 import classification

base = Path('results/training_v5')
ev = base/'evaluation'
out = base/'summary'
out.mkdir(exist_ok=True)
figs = Path('docs/finalisation/v5')
figs.mkdir(exist_ok=True)
lock = json.loads((base/'frozen.json').read_text())
seal = json.loads((ev/'seal.json').read_text())
require(seal['frozen']==sha(base/'frozen.json'),'lock changed')
done = json.loads((ev/'complete.json').read_text())
files = [ev/f'fold{k}.csv' for k in (1,2,3)]
require([sha(f) for f in files]==done['hashes'],'predictions changed')
d = pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
models = ['SIFT','M2','M4']
colors = ['#007872','#285aa7','#b54425']
stats = ['accuracy','balanced','precision','recall','f1','fpr','dice','iou','gated','auth_area','ms']
def measure(g):
    r = classification(g.label,g.pred)
    r.update(n=len(g),groups=g.scene_id.nunique(),dice=g.dice.mean(),iou=g.iou.mean(),
             gated=g.gated.mean(),auth_area=g[g.label==0].area.mean(),ms=g.ms.mean(),
             median_ms=g.ms.median(),p95_ms=g.ms.quantile(.95))
    return r

def save(name,rows):
    df = pd.DataFrame(rows)
    df.to_csv(out/(name+'.csv'),index=False)
    return df

by_scene,by_fold,all_rows = [],[],[]
for tag in models:
    group = d[d.model==tag]
    require(len(group)==306 and group.sample_id.is_unique,'coverage')
    all_rows.append(dict(model=tag,**measure(group)))
    for k,g in group.groupby('fold'):
        ref = manifest(k,'outer')
        require(g.sample_id.tolist()==ref.sample_id.tolist() and g.label.tolist()==ref.label.tolist()
                and g.scene_id.tolist()==ref.scene_id.tolist(),'wrong outer')
        th = seal['sift_config']['image_threshold'] if tag=='SIFT' else next(
            r['thresholds'][0] for r in lock['runs'] if r['config']['tag']==f'{tag}_fold{k}')
        require(((g.score>=th)==g.pred).all(),'decision drift')
        pos = g[g.label==1]
        require(np.allclose(pos.dice,2*pos.ptp/(2*pos.ptp+pos.pfp+pos.pfn)) and
                np.allclose(pos.iou,pos.ptp/(pos.ptp+pos.pfp+pos.pfn)),'pixel counts')
        for scene,s in g.groupby('scene_id'):
            by_scene.append(dict(model=tag,fold=k,scene=scene,**measure(s)))
        by_fold.append(dict(model=tag,fold=k,auc=roc_auc_score(g.label,g.score),**measure(g)))
scene = save('scenes',by_scene)
fold = save('fold_images',by_fold)
images = save('images',all_rows)
save('predictions',d)
mac = scene.groupby(['model','fold'])[stats].mean().reset_index()
mac = mac.merge(fold[['model','fold','auc','groups','n']])
save('fold_macro',mac)
for name,df in [('fold_macro',mac),('fold_images',fold)]:
    df.groupby('model')[stats+['auc']].agg(['mean','std']).to_csv(out/(name+'_mean_sd.csv'))
rng = np.random.default_rng(42)
draws = rng.integers(0,19,(10000,19))
arr = {}
summ = []
for tag in models:
    sub = scene[scene.model==tag].sort_values('scene')
    require(len(sub)==19,'scenes')
    arr[tag] = sub[stats].to_numpy()
arr['M4-M2'] = arr['M4']-arr['M2']
for tag,x in arr.items():
    means = x[draws].mean(axis=1)
    lo,hi = np.quantile(means,[.025,.975],axis=0)
    for j,key in enumerate(stats):
        summ.append(dict(model=tag,metric=key,mean=x[:,j].mean(),sd_scene=x[:,j].std(ddof=1),
                         low=lo[j],high=hi[j]))
ci = save('macro_intervals',summ)
scene.groupby('model')[stats].mean().to_csv(out/'macro.csv')
plt.rcParams.update({'font.size':10,'axes.titleweight':'bold','axes.spines.top':False,
                     'axes.spines.right':False,'text.color':'#102b4e'})
fig,axs = plt.subplots(2,3,figsize=(13,7),sharey=True,layout='constrained')
training,calibration,sensitivity,limits = [],[],[],[]
for run in lock['runs']:
    cfg = run['config']
    tag,k = cfg['model'],cfg['fold']
    folder = base/cfg['tag']
    hist = pd.read_csv(folder/'history.csv')
    ep = run['best_epoch']
    best = hist.iloc[ep-1]
    require(np.isclose(best.val_loss,run['best_loss']) and sha(folder/'best.pt')==run['sha256'],'checkpoint')
    training.append(dict(model=tag,fold=k,epochs=len(hist),best=ep,stop=run['stop'],
                         loss=best.loss,val_loss=best.val_loss,train_seconds=hist.train_seconds.sum(),
                         seconds=run['seconds'],peak_MiB=run['peak_MiB'],admissible=run['admissible'],
                         image=run['thresholds'][0],pixel=run['thresholds'][1],path=run['path'],sha256=run['sha256']))
    c = pd.read_csv(folder/'calibration.csv')
    calibration.append(c.assign(model=tag,fold=k))
    grid = pd.read_csv(folder/'grid.csv').drop_duplicates('image')
    safe = grid.fpr<=.25+1e-12
    detects = grid.recall>=.5-1e-12
    limits.append(dict(model=tag,fold=k,admissible_count=int((safe&detects).sum()),
                       max_recall_under_cap=grid.loc[safe,'recall'].max(),
                       min_fpr_at_recall=grid.loc[detects,'fpr'].min()))
    scores = pd.read_csv(folder/'scores.csv',float_precision='round_trip')
    for omit in sorted(scores.scene_id.unique()):
        subset = scores[scores.scene_id!=omit].copy()
        subset['pred'] = subset.score>=run['thresholds'][0]
        rates = subset.groupby(['scene_id','label']).pred.mean().unstack().mean()
        sensitivity.append(dict(model=tag,fold=k,omitted=omit,fpr=rates[0],recall=rates[1],
                                balanced=(1+rates[1]-rates[0])/2))
    ax = axs[int(tag=='M4'),k-1]
    ax.plot(hist.epoch,hist.loss,'.-',color=colors[1],label='Entraînement')
    ax.plot(hist.epoch,hist.val_loss,'.-',color=colors[2],label='Calibration interne')
    ax.axvline(ep,color=colors[0],ls='--',label='Époque retenue')
    ax.set(title=f'{tag}   /   pli {k}   ·   époque {ep}',xlabel='Époque',xticks=range(1,9))
    ax.grid(alpha=.15)
    if k==1:
        ax.set_ylabel('Perte totale')
axs[0,0].legend(fontsize=8)
fig.suptitle('V5   •   Apprentissage et sélection interne',fontsize=16)
fig.savefig(figs/'apprentissage.png',dpi=155)
plt.close(fig)
save('training',training)
save('calibration',pd.concat(calibration))
save('sensitivity',sensitivity)
save('constraints',limits)
fig,axes = plt.subplots(3,4,figsize=(11,8),layout='constrained')
for i,tag in enumerate(models):
    for j,part in enumerate([1,2,3,0]):
        ax = axes[i,j]
        r = (fold[(fold.model==tag)&(fold.fold==part)] if part else images[images.model==tag]).iloc[0]
        cm = np.array([[r.tn,r.fp],[r.fn,r.tp]])
        ax.imshow(cm/cm.sum(1,keepdims=True),vmin=0,vmax=1,cmap='Blues')
        for (y,x),n in np.ndenumerate(cm):
            ax.text(x,y,str(int(n)),ha='center',va='center',fontsize=14,
                    color='white' if n/cm[y].sum()>.53 else '#102b4e')
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Auth.','Fals.'],yticklabels=['Auth.','Fals.'])
        if i==0: ax.set_title(f'Pli {part}' if part else '306 images')
        if j==0: ax.set_ylabel(tag+'  •  Vérité')
        if i==2: ax.set_xlabel('Prédiction')
fig.suptitle('Matrices de confusion   •   effectifs et proportions par ligne',fontsize=15)
fig.savefig(figs/'confusion.png',dpi=155)
plt.close(fig)
fig,axes = plt.subplots(2,3,figsize=(13,7),layout='constrained')
for ax,key,title in zip(axes.flat,['balanced','recall','fpr','dice','iou','auc'],
                        ['Accuracy équilibrée','Rappel','Faux positifs','Dice','IoU','AUC ROC par image']):
    for i,tag in enumerate(models):
        sub = mac[mac.model==tag]
        ax.bar(sub.fold+(i-1)*.24,sub[key],width=.22,color=colors[i],label=tag)
    ax.set(xticks=[1,2,3],xticklabels=['Pli 1','Pli 2','Pli 3'],title=title,
           ylim=(0,1.03 if key not in ('dice','iou') else max(.1,mac[key].max()*1.15)))
    ax.grid(axis='y',alpha=.15)
    if key in ['balanced','recall','fpr']:
        ax.axhline(dict(balanced=.6,recall=.5,fpr=.25)[key],ls='--',color='#555555')
axes[0,0].legend(ncol=3,fontsize=8)
fig.suptitle('V5   •   Moyennes par scène, sauf AUC   |   pointillés = objectifs',fontsize=15)
fig.savefig(figs/'plis.png',dpi=155)
plt.close(fig)
print('Verified',len(d),'predictions')


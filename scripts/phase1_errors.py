"""Statistiques descriptives des décisions archivées. Aucune optimisation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve
from src.metrics_v3 import summarize

out = Path('docs/finalisation/phase1')
out.mkdir(exist_ok=True)
v = Path('results/evaluation_v4')
tr = Path('results/training_v3')
lock = json.loads((v/'frozen_protocol.json').read_text(encoding='utf8'))['models']
manifest = pd.read_csv('data/processed/v2/unified_v2.csv').set_index('sample_id')
names = ['M0','M1','M2_42','M3_42','M4_42','M5_42']
parts = dict(val='Validation de base',test='Test interne',robustness='Robustesse',
             external='COVERAGE',reserve='CASIA historique')
navy, teal, red = '#102b4e','#007e80','#bd462e'
plt.rcParams.update({'text.color':navy,'axes.labelcolor':navy,'axes.spines.top':False,
                     'axes.spines.right':False,'font.size':9,'axes.titleweight':'bold'})
metrics, strata, scenes, errors = [], [], [], []
base = {}
for part,title in parts.items():
    fig,axes = plt.subplots(6,4,figsize=(14,15),layout='constrained')
    fig.suptitle(title+'   /   '+('Développement' if part=='val' else 'Évaluation historique')+
                 '     •     bleu = authentique     orange = falsifiée',fontsize=16)
    for j,tag in enumerate(names):
        model = tag[:2]
        path = v/f'{part}_{tag}.csv'
        if part=='val':
            path = tr/f'v3_01/{tag}_validation.csv' if j<2 else next(tr.glob(f'*/{tag}/validation.csv'))
        d = pd.read_csv(path)
        ids = manifest.loc[d.sample_id].reset_index()
        assert ids.label.equals(d.label) and ids.split.eq(part).all() and d.sample_id.is_unique
        for col in ['mask_area_ratio','region_texture','transformation','variant']:
            d[col] = ids[col]
        e = lock[tag]
        t = e['thresholds'][0] if j>=2 else e['config']['image_threshold']
        assert ((d.score>=t)==d.pred).all()
        r = summarize(d)
        pos,neg = d[d.label==1],d[d.label==0]
        assert np.allclose(pos.dice,2*pos.ptp/(2*pos.ptp+pos.pfp+pos.pfn))
        row = dict(part=part,model=model,n=len(d),specificity=1-r['fpr'],
                   gated=(pos.pred*pos.dice).mean(),threshold=t,**r)
        for sub,key in [(neg,'auth'),(pos,'fake')]:
            for q in [0,.25,.5,.75,1]:
                row[key+str(int(q*100))] = sub.score.quantile(q)
        metrics.append(row)
        errors.append(d.loc[d.label!=d.pred,['sample_id','scene_id','label','score','pred','dice']]
                      .assign(part=part,model=model))
        if part in ('val','test'):
            for scene,g in d.groupby('scene_id'):
                scenes.append(dict(part=part,model=model,scene=scene,n=len(g),**summarize(g)))
        if part=='test':
            base[model] = d.set_index(['group_id','label'])
        def record(axis,key,g):
            p = g[g.label==1]
            z = dict(part=part,model=model,axis=axis,key=key,n=len(p),scenes=p.scene_id.nunique(),
                     recall=p.pred.mean(),fn=int((1-p.pred).sum()),dice=p.dice.mean(),iou=p.iou.mean())
            if axis in ('degradation','variant'):
                ref = base[model].loc[pd.MultiIndex.from_frame(g[['group_id','label']])].reset_index()
                z.update(fpr=g[g.label==0].pred.mean(),delta_dice=z['dice']-ref.dice.mean(),
                         delta_recall=z['recall']-ref[ref.label==1].pred.mean(),
                         delta_fpr=g[g.label==0].pred.mean()-ref[ref.label==0].pred.mean())
            strata.append(z)
        for axis,col in [('size',pd.cut(pos.mask_area_ratio,[0,.02,.05,1],labels=['small','medium','large'])),
                         ('texture',pd.cut(pos.region_texture,[-1,20,40,256],labels=['low','mid','high'])),
                         ('transform',pos.transformation)]:
            for key,g in pos.groupby(col,observed=True):
                record(axis,key,g)
        if part=='robustness':
            # NA est le code du bruit, souvent lu comme valeur manquante.
            for axis,col in [('degradation',d.variant.str[:2]),('variant',d.variant)]:
                for key,g in d.groupby(col):
                    record(axis,key,g)
        a,b,c,h = axes[j]
        cm = np.array([[r['tn'],r['fp']],[r['fn'],r['tp']]])
        a.imshow(cm,cmap='Blues',vmin=0,vmax=cm.max())
        for (y,x),count in np.ndenumerate(cm):
            a.text(x,y,str(count),ha='center',va='center',fontsize=12,
                   color='white' if count>.55*cm.max() else navy)
        a.set(xticks=[0,1],yticks=[0,1],xlabel='Prédiction',ylabel=model+'   •   Vérité')
        for g,color in [(neg,navy),(pos,red)]:
            b.hist(g.score,bins=np.linspace(0,1,21) if j!=1 else np.geomspace(1,max(10,d.score.max()+1),17)-1,
                   alpha=.62,color=color)
        if j==1:
            b.set_xscale('symlog',linthresh=1)
        b.axvline(t,color=teal,ls='--')
        b.set_xlabel(('Correspondances' if j==1 else 'Score')+f'   •   seuil {t:.3g}')
        fpr,tpr,_ = roc_curve(d.label,d.score)
        pr,rec,_ = precision_recall_curve(d.label,d.score)
        c.plot([0,1],[0,1],'--',color='silver')
        c.plot(fpr,tpr,color=teal)
        c.set_xlabel(f"FPR    •    AUC {r['roc_auc']:.3f}")
        c.set_ylabel('Rappel')
        h.axhline(d.label.mean(),ls='--',color='silver')
        h.step(rec,pr,where='post',color=teal)
        h.set_xlabel(f"Rappel    •    AP {r['average_precision']:.3f}")
        h.set_ylabel('Précision')
        for ax in (c,h):
            ax.set(xlim=(-.02,1.02),ylim=(-.02,1.02))
        if j==0:
            for ax,s in zip(axes[j],['Confusion','Effectifs par score','ROC','Précision – rappel']):
                ax.set_title(s)
    fig.savefig(out/f'{part}.png',dpi=140)
    plt.close(fig)
for name,data in [('metrics',metrics),('strata',strata),('scenes',scenes)]:
    pd.DataFrame(data).to_csv(out/f'{name}.csv',index=False)
pd.concat(errors).to_csv(out/'errors.csv',index=False)
fig,axs = plt.subplots(1,3,figsize=(14,4),layout='constrained')
d = pd.read_csv('results/history_rgb.csv')
for key,label in [('train_loss','Train'),('val_loss','Validation')]:
    axs[0].plot(d.epoch,d[key],'.-',label=label)
for tag in names[2:]:
    d = pd.read_csv(next(tr.glob(f'*/{tag}/history.csv')))
    for ax,key in zip(axs[1:],['loss','dice']):
        ax.plot(d.epoch,d[key],'.-',label=tag[:2])
for ax,title in zip(axs,['M0 • pertes','M2–M5 • perte train','M2–M5 • Dice validation']):
    ax.set(title=title,xlabel='Époque')
    ax.legend(ncol=2)
    ax.grid(alpha=.15)
fig.savefig(out/'loss.png',dpi=150)
plt.close(fig)
s = pd.DataFrame(strata)
fig,axes = plt.subplots(2,2,figsize=(13,8),layout='constrained')
for ax,(axis,part,key,title) in zip(axes.flat,[
    ('size','external','dice','COVERAGE • Dice par taille'),
    ('texture','external','dice','COVERAGE • Dice par écart type'),
    ('transform','test','recall','Interne • rappel par transformation'),
    ('degradation','robustness','delta_dice','Robustesse • variation de Dice vs base')]):
    g = s[(s.axis==axis)&(s.part==part)]
    m = g.pivot(index='model',columns='key',values=key)
    if axis=='size': m=m.reindex(columns=['small','medium','large'])
    if axis=='texture': m=m.reindex(columns=['low','mid','high'])
    lim = np.nanmax(np.abs(m.values))
    ax.imshow(m,cmap='RdBu' if key=='delta_dice' else 'Blues',aspect='auto',
              vmin=-lim if key=='delta_dice' else 0,vmax=lim)
    ax.set(xticks=range(len(m.columns)),yticks=range(6),yticklabels=m.index,title=title)
    ax.set_xticklabels([f'{k}\nn={g[g.key==k].n.iloc[0]}' if k in g.key.values else k for k in m.columns])
    for (i,j),z in np.ndenumerate(m.values):
        ax.text(j,i,f'{z:.3f}' if np.isfinite(z) else '—',ha='center',va='center',
                color='white' if abs(z)>.57*lim else navy)
fig.savefig(out/'strates.png',dpi=150)


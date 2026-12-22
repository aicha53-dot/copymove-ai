import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,auc,precision_recall_curve,average_precision_score


def classification(y,pred):
    y,pred=np.asarray(y,bool),np.asarray(pred,bool)
    tn,fp,fn,tp=np.bincount(2*y.astype(int)+pred,minlength=4).tolist()
    return dict(tn=tn,fp=fp,fn=fn,tp=tp,accuracy=float((pred==y).mean()),
        precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),f1=2*tp/max(2*tp+fp+fn,1),
        fpr=fp/max(fp+tn,1),fnr=fn/max(fn+tp,1),
        balanced=.5*(tp/max(tp+fn,1)+tn/max(tn+fp,1)))


def pixels(tp,fp,fn):
    return dict(dice=2*tp/np.maximum(2*tp+fp+fn,1),iou=tp/np.maximum(tp+fp+fn,1),
                pixel_precision=tp/np.maximum(tp+fp,1),pixel_recall=tp/np.maximum(tp+fn,1))


def choose(y,scores,stats,grid):
    # stats [threshold,image,3] = TP,FP,FN at native resolution
    y=np.asarray(y)
    def c(t):
        r=classification(y,scores>=t)
        return .5*r['f1']-.2*r['fpr']
    def m(i):
        tp,fp,fn=stats[i].T
        return .5*pixels(tp,fp,fn)['dice'][y==1].mean()-.2*fp[y==0].mean()/512**2
    return [max(grid,key=c),grid[max(range(len(grid)),key=m)]]


def summarize(frame):
    y=frame.label.to_numpy()
    r=classification(y,frame.pred)
    if len(set(y))==2:
        p,rec,_=precision_recall_curve(y,frame.score)
        r.update(roc_auc=roc_auc_score(y,frame.score),pr_auc=auc(rec,p),
                 average_precision=average_precision_score(y,frame.score))
    pos=frame[frame.label==1]
    r['auth_area']=frame.loc[frame.label==0,'area'].mean()
    if len(pos):
        for k in ['dice','iou','pixel_precision','pixel_recall']:
            r[k]=pos[k].mean()
        for k,v in pixels(*[pos[t].sum() for t in ['ptp','pfp','pfn']]).items():
            r['micro_'+k]=float(v)
        r['scene_dice']=pos.groupby('scene_id').dice.mean().mean()
        r['group_dice']=pos.groupby('group_id').dice.mean().mean()
    if len(set(y))==2:
        r['objective']=.5*(r['f1']+r['dice'])-.2*(r['fpr']+r['auth_area'])
    return r


def details(rows,scores,stats,grid,thresholds):
    frame=rows[['sample_id','label','scene_id','group_id','variant','transformation',
                'degradation','degradation_level','image_format','dataset','region_texture','mask_area_ratio']].copy()
    frame['score']=scores
    frame['pred']=(scores>=thresholds[0]).astype(int)
    tp,fp,fn=stats[grid.index(thresholds[1])].T
    frame['area']=(tp+fp)/512**2
    frame['ptp'],frame['pfp'],frame['pfn']=tp,fp,fn
    for k,v in pixels(tp,fp,fn).items():
        frame[k]=np.where(frame.label==1,v,np.nan)
    return frame

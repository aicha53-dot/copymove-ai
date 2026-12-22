"""Group scenes before freezing a CASIA holdout. No metric-driven selection."""
from audit_v2 import OUT,AUD,CFG,INDEX,save,read,sha
import pandas as pd
import json, itertools, hashlib
from pathlib import Path as P

CAS='CASIA_CMFD'


def family(split):
    return 'test' if split=='robustness' else split


def reserve(scenes):
    ordered=sorted(set(scenes),key=lambda x:hashlib.sha256(f"{CFG['seed']}:{x}".encode()).digest())
    return set(ordered[:round(len(ordered)*CFG['casia_reserve'])])


def validate(df):
    if not df.sample_id.is_unique or not df.image_path.is_unique:
        raise ValueError('duplicate id or path')
    if not df.label.isin([0,1]).all():
        raise ValueError('label')
    active=df[df.split!='excluded'].copy()
    active['partition']=active.split.map(family)
    for key in ('group_id','scene_id','image_sha256','pixel_hash'):
        if active.groupby(key).partition.nunique().max()>1:
            raise ValueError('leak '+key)
    if not active.loc[active.dataset=='COVERAGE','split'].eq('external').all():
        raise ValueError('external contamination')
    if not active.loc[active.dataset==CAS,'split'].isin(['train','reserve']).all():
        raise ValueError('unexpected CASIA partition')
    if not active.groupby('group_id').label.nunique().eq(2).all():
        raise ValueError('incomplete group')
    if not active.groupby('group_id').original_id.nunique().eq(1).all():
        raise ValueError('parent conflict')
    if not ((active.mask_pixels.astype(float)>0)==active.label.astype(bool)).all():
        raise ValueError('annotation')


def group(df):
    parent={k:k for k in df.scene_id.unique()}
    def root(k):
        while parent[k]!=k:
            parent[k]=parent[parent[k]]
            k=parent[k]
        return k
    def merge(a,b):
        x,y=sorted((root(a),root(b)))
        parent[y]=x
    report=[]
    conflicts=set()
    def link(a,b,kind,d=None,p=None):
        if a.dataset==b.dataset==CAS:
            merge(a.scene_id,b.scene_id)
            action='link_family'
        elif CAS in (a.dataset,b.dataset):
            conflicts.add(a.scene_id if a.dataset==CAS else b.scene_id)
            action='exclude_CASIA_scene'
        elif a.scene_id==b.scene_id:
            action='same_historical_scene'
        else:
            action='review_frozen' if family(a.split)!=family(b.split) else 'same_partition'
        report.append(dict(left=a.sample_id,right=b.sample_id,kind=kind,distance_d=d,distance_p=p,action=action))
    for _,part in df[df.pixel_hash.duplicated(False)].groupby('pixel_hash'):
        for a,b in itertools.combinations(part.itertuples(),2):
            link(a,b,'file' if a.image_sha256==b.image_sha256 else 'pixels')
    base=[(r,int(r.dhash,16),int(r.phash,16)) for r in df[df.variant=='BASE'].itertuples()]
    for (a,x,y),(b,z,w) in itertools.combinations(base,2):
        if a.group_id==b.group_id or a.pixel_hash==b.pixel_hash:
            continue
        d,p=(x^z).bit_count(),(y^w).bit_count()
        if d<=CFG['dhash_distance'] or p<=CFG['phash_distance']:
            link(a,b,'perceptual',d,p)
    save(pd.DataFrame(report),AUD/'duplicates.csv')
    df.scene_id=df.scene_id.map(root)
    blocked=df.scene_id.isin({root(k) for k in conflicts})
    df.loc[blocked,['split','annotation_status','exclusion_reason']]=['excluded','excluded','cross_corpus_similarity']
    # Quarantine whole CASIA components with identical decoded images under different labels.
    cas=df.dataset==CAS
    clash=df[cas].groupby('pixel_hash').label.nunique()
    bad=df.loc[cas & df.pixel_hash.isin(clash[clash>1].index),'scene_id']
    df.loc[df.scene_id.isin(bad),['split','annotation_status','exclusion_reason']]=['excluded','excluded','label_collision']
    for _,part in df[cas & df.split.eq('train')].groupby('pixel_hash'):
        if len(part)>1:
            # preserve distinct parent links: remove redundant duplicate only if family stays paired
            for idx in part.sort_values('sample_id').index[1:]:
                g=df.at[idx,'group_id']
                targets=(df.group_id==g) if df.at[idx,'label']==0 or df.loc[df.group_id==g,'label'].sum()==1 else df.index==idx
                df.loc[targets,['split','annotation_status','exclusion_reason']]=['excluded','excluded','duplicate_CASIA']
    hold=reserve(df.loc[cas & df.split.eq('train'),'scene_id'])
    df.loc[df.scene_id.isin(hold) & df.split.eq('train'),'split']='reserve'
    return df


def main():
    names=['comofod','coverage','casia']
    frames=[read(OUT/(k+'_audit.csv')) for k in names]
    df=group(pd.concat(frames,ignore_index=True).fillna('NA'))
    validate(df)
    old=read(INDEX)
    merged=old.merge(df,left_on='image',right_on='image_path',suffixes=('_old',''),validate='one_to_one')
    if len(merged)!=10166 or not (merged.split.map(family)==merged.split_old).all() or not (merged.image_sha256==merged.sha256).all():
        raise ValueError('history drift')
    for k,part in zip(names,frames):
        save(df[df.dataset==part.dataset.iloc[0]],OUT/(k+'_v2.csv'))
    save(df,OUT/'unified_v2.csv')
    cfg=json.loads(P('data/processed/preprocessing.json').read_text())
    a=df[(df.dataset=='CoMoFoD') & (df.split=='train') & df.variant.isin(cfg['train_variants'])]
    b=df[(df.dataset==CAS)&(df.split=='train')]
    if len(a)!=2198 or set(b.label)!={0,1}:
        raise ValueError('training selection')
    save(a,OUT/'experiment_A.csv')
    save(pd.concat([a,b]),OUT/'experiment_B.csv')
    for k in ['test','val','external','reserve','robustness']:
        part=df[df.split==k]
        if k=='val':
            part=part[part.variant=='BASE']
        save(part,OUT/(k+'.csv'))
    exclusions=df.loc[df.split=='excluded',['dataset','sample_id','original_id','exclusion_reason']]
    log=read(AUD/'casia_pairs.csv')
    dropped=log[log.reason!='NA'][['positive','parent','reason']].copy()
    dropped.columns=['sample_id','original_id','exclusion_reason']
    dropped['dataset']=CAS
    unused=sorted(set(log.parent)-set(df.loc[df.dataset==CAS,'original_id']))
    orphans=pd.DataFrame([dict(dataset=CAS,sample_id=k,original_id=k,exclusion_reason='no_accepted_positive') for k in unused])
    save(pd.concat([exclusions,dropped,orphans]),AUD/'exclusions.csv')
    counts=df.groupby(['dataset','split']).agg(groups=('group_id','nunique'),scenes=('scene_id','nunique'),
        rows=('label','size'),positives=('label','sum')).reset_index()
    save(counts,AUD/'partitions.csv')
    print(counts.to_string(index=False))
    print('A/B',len(a),len(a)+len(b))
    lock={p.name:sha(p) for p in sorted(OUT.glob('*.csv')) if not p.name.endswith('_audit.csv')}
    (AUD/'manifest_sha256.json').write_text(json.dumps(lock,indent=2))


if __name__=='__main__':
    main()

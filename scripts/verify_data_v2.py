"""Cross-check V2 and the private historical inventory. No model is built."""
from audit_v2 import AUD,CA,CO,OUT,CFG,sha,save,read,cv2,np,pd,P,json,sys
from merge_v2 import validate, family
sys.path.insert(0,str(P.cwd()))
from scripts.check_integrity import verify
from concurrent.futures import ThreadPoolExecutor


def integrity():
    result=verify(P('.venv-backup-phase1/20261214-061350/hashes.json'))
    forbidden=[k for k in result['additions'] if not k.startswith(('data/raw/v2/','data/processed/v2/'))]
    report=dict(checked=result['checked'],changed=result['changed_or_missing'],forbidden=forbidden,
                authorized_additions=len(result['additions'])-len(forbidden),groups=result['groups'])
    (AUD/'integrity.json').write_text(json.dumps(report,indent=2))
    if report['changed'] or forbidden:
        raise ValueError(report)
    print('Historical integrity',report['checked'],flush=True)


def check_mask(r):
    m=cv2.imread(r.mask_union_path,-1)
    if m.shape!=(r.height,r.width) or not np.isin(m,[0,1]).all() or bool(m.any())!=bool(r.label):
        raise ValueError(r.sample_id)
    if sha(P(r.mask_union_path))!=r.mask_sha256 or m.sum()!=float(r.mask_pixels):
        raise ValueError(r.sample_id)
    if r.label and r.dataset!='CoMoFoD':
        s,d=[cv2.imread(p,-1) for p in (r.mask_source_path,r.mask_destination_path)]
        if not s.any() or not d.any() or not np.array_equal(s|d,m):
            raise ValueError(r.sample_id)
    size=CFG['preprocessing']['size']
    scale=size/max(m.shape)
    if r.label and not cv2.resize(m,(round(scale*r.width),round(scale*r.height)),interpolation=cv2.INTER_NEAREST).any():
        raise ValueError('target lost '+r.sample_id)


def inspect_co(i):
    paths=[CO/f'{i:03d}_{k}.png' for k in 'OFMB']
    a,b,c,u=[cv2.imread(str(p),1) for p in paths]
    mask=u.max(2)>127
    support=c.max(2)>0
    delta=cv2.absdiff(a,b).max(2)
    return dict(group_id=f'C{i:03d}',M_sha256=sha(paths[2]),B_sha256=sha(paths[3]),
                M_support=int(support.sum()),B_diagnostic_pixels=int(mask.sum()),
                B_M_support_iou=(mask&support).sum()/(mask|support).sum(),
                change_inside_B=delta[mask].sum()/max(1,delta.sum()),
                B_channel_equal=bool((u.max(2)==u.min(2)).all()),
                B_values=' '.join(map(str,np.unique(u))))


def extra_scan(df):
    # Exhaustive cross-partition screen including all 24 postprocessing variants.
    keys=df.split.map(family).to_numpy()
    hashes=[np.array([int(x,16) for x in df[k]],dtype=np.uint64) for k in ['dhash','phash']]
    labels=df.sample_id.to_numpy()
    rows=[]
    for i in range(0,len(df),96):
        d,p=[np.bitwise_count(x[i:i+96,None]^x[None,:]) for x in hashes]
        match=((d<=CFG['dhash_distance'])|(p<=CFG['phash_distance'])) & (keys[i:i+96,None]!=keys[None,:])
        for a,b in zip(*np.where(match)):
            if i+a<b:
                rows.append((labels[i+a],labels[b],d[a,b],p[a,b]))
    save(pd.DataFrame(rows,columns=['left','right','dhash_distance','phash_distance']),AUD/'cross_partition_candidates.csv')
    print('Cross partition',len(rows),flush=True)


if __name__=='__main__':
    df=read(OUT/'unified_v2.csv')
    validate(df)
    active=df[df.split!='excluded']
    extra_scan(active)
    with ThreadPoolExecutor(5) as pool:
        save(pd.DataFrame(pool.map(inspect_co,range(1,201))),AUD/'comofod_alignment.csv')
        list(pool.map(check_mask,active.itertuples(index=False)))
    print('Masks OK',len(active),flush=True)
    integrity()

"""Descriptive train-only audit. No model fit; no encoded bytes retained."""
from train_v3 import ROOT,DATA,LOCK,sha,subset,dump,cv2,np,pd,C,ThreadPoolExecutor,transform
from PIL import Image
from pathlib import Path


def artifact(g):
    # Ratio of differences across the JPEG 8x8 grid to differences at other positions.
    edge=0.;body=0.
    for a in (g,g.T):
        d=np.abs(np.diff(a.astype('float32'),axis=1))
        boundary=(np.arange(1,a.shape[1])%8)==0
        edge+=float(d[:,boundary].mean())
        body+=float(d[:,~boundary].mean())
    return edge/max(body,1e-6)


def measure(r):
    img=cv2.imread(r.image_path)
    raw=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    ok,enc=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,85])
    if not ok:
        raise ValueError('encoding failed')
    rec=cv2.cvtColor(cv2.imdecode(enc,1),cv2.COLOR_BGR2GRAY)
    return dict(sample_id=r.sample_id,label=r.label,fmt=r.image_format,dataset=r.dataset,
                width=r.width,height=r.height,group=r.group_id,raw=artifact(raw),q85=artifact(rec),
                mae=cv2.absdiff(raw,rec).mean())


def bias():
    path=DATA/'experiment_B.csv'
    if sha(path)!=LOCK[path.name]:
        raise ValueError('manifest')
    df=pd.read_csv(path)
    if len(df)!=4074 or not df.split.eq('train').all() or set(df.dataset)!={'CoMoFoD','CASIA_CMFD'}:
        raise ValueError('training only')
    with ThreadPoolExecutor(4) as pool:
        a=pd.DataFrame(pool.map(measure,df.itertuples()))
    a['mixed']=a.raw
    # same Bernoulli probability for each record
    use=np.random.default_rng(42).random(len(a))<.5
    a.loc[use,'mixed']=a.loc[use,'q85']
    for name,group in [('formats',['dataset','label','fmt']),('resolution',['dataset','width','height','label']),
                       ('classes',['dataset','label'])]:
        a.groupby(group).agg(n=('label','size'),groups=('group','nunique'),raw=('raw','mean'),
            q85=('q85','mean'),mixed=('mixed','mean'),mae=('mae','mean')).reset_index().to_csv(ROOT/(name+'.csv'),index=False)
    c=a[a.dataset=='CASIA_CMFD']
    j=c[c.fmt=='JPEG']
    result={'records':len(c),'tiff_accuracy':(c.fmt.eq('TIFF')==c.label).mean(),
            'tiff_balanced_accuracy':.5*(c[c.label==1].fmt.eq('TIFF').mean()+c[c.label==0].fmt.ne('TIFF').mean()),
            'jpeg_n':len(j),'jpeg_accuracy':(j.label==0).mean(),'jpeg_balanced_accuracy':.5,
            'jpeg_q85':85,'seed':42,'probability':.5,'training':False}
    dump(ROOT/'bias.json',result)
    print(result,flush=True)


def photo(item):
    r,mode=item
    rgb=cv2.cvtColor(cv2.imread(r.image_path),cv2.COLOR_BGR2RGB)
    y=cv2.imread(r.mask_union_path,0)
    x=transform(rgb,y,mode,256)[0].numpy()
    g=cv2.cvtColor((x.transpose(1,2,0)*255).round().astype('uint8'),cv2.COLOR_RGB2GRAY)
    f=g.astype('float32')
    hh=f[::2,::2]+f[1::2,1::2]-f[1::2,::2]-f[::2,1::2]
    edge=cv2.Canny(g,100,200)>0
    return dict(id=r.sample_id,mode=mode,contrast=g.std(),lap=cv2.Laplacian(g,cv2.CV_32F).var(),
                noise=np.median(np.abs(hh))/1.34898,edge=edge.mean()),np.bincount(g.ravel(),minlength=256),edge


def filters():
    import torch
    torch.set_num_threads(1)
    rows=subset(C['pilot_pairs'])
    hist={};summary=[];ref={}
    with ThreadPoolExecutor(4) as pool:
        for mode in C['preprocessing']:
            h=np.zeros(256)
            for d,b,e in pool.map(photo,[(r,mode) for r in rows.itertuples()]):
                h+=b
                if mode=='rgb':
                    ref[d['id']]=e
                orig=ref[d['id']]
                d['edge_retention']=(orig&e).sum()/max(1,orig.sum())
                summary.append(d)
            hist[mode]=h
    pd.DataFrame(hist).to_csv(ROOT/'histograms.csv',index_label='intensity')
    pd.DataFrame(summary).groupby('mode').mean(numeric_only=True).to_csv(ROOT/'signals.csv')


def sizes():
    out=[]
    for split,rows in [('A',subset(0)),('val',pd.read_csv(DATA/'val.csv'))]:
        for r in rows[rows.label==1].drop_duplicates('group_id').itertuples():
            m=cv2.imread(r.mask_union_path,0)
            for s in (256,384):
                y=cv2.resize(m,(s,s),interpolation=cv2.INTER_NEAREST)
                out.append(dict(split=split,group=r.group_id,size=s,pixels=y.sum(),native=m.sum(),
                                area_error=abs(y.mean()-m.mean()),padding=0))
    pd.DataFrame(out).to_csv(ROOT/'resolution_check.csv',index=False)


if __name__=='__main__':
    bias()
    sizes()
    filters()

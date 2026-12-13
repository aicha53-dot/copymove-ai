"""Pipeline scientifique réutilisable. Les chemins sont relatifs au dépôt."""
from pathlib import Path
import re, hashlib, itertools, random, json
import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

EXT = {'.png','.jpg','.jpeg','.tif','.tiff','.bmp'}
COLS = ['dataset','group','label','image','mask','mask2','variant','transform']

def root_dir():
    for p in [Path.cwd(), *Path.cwd().parents]:
        if (p/'data'/'raw').is_dir() and (p/'src').is_dir():
            return p
    raise FileNotFoundError('Ouvrir le dossier copymove-ai dans VS Code.')

def sha256(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def inventory(root):
    rows, issues = [], []
    base = root/'data/raw/comofod'
    lookup = {}
    for p in sorted(base.rglob('*')):
        if not p.is_file() or p.suffix.lower() not in EXT:
            continue
        m = re.fullmatch(r'(\d{3})_([OFMB])(?:_([A-Z]{2}\d+))?',p.stem,re.I)
        if not m:
            issues.append((str(p.relative_to(root)),'nom CoMoFoD non reconnu'))
            continue
        gid, kind, var = m.groups()
        if not 1 <= int(gid) <= 200:
            issues.append((str(p.relative_to(root)),'hors CoMoFoD Small'))
            continue
        lookup.setdefault((gid,kind.upper(),(var or 'BASE').upper()),[]).append(p)
    def rel(p): return p.relative_to(root).as_posix()
    for (gid,kind,var),paths in sorted(lookup.items()):
        if kind not in ('O','F'): continue
        if len(paths)!=1:
            issues.append((str((gid,kind,var)),'identifiant ambigu : ne garder qu’une extraction'))
            continue
        masks = lookup.get((gid,'B','BASE'),[])
        if kind=='F' and len(masks)!=1:
            issues.append((rel(paths[0]),'masque B absent ou ambigu'))
            continue
        rows.append(['CoMoFoD','C'+gid,int(kind=='F'),rel(paths[0]),rel(masks[0]) if kind=='F' else '', '',var,['translation','rotation','scaling','distortion','combination'][(int(gid)-1)//40]])
    base = root/'data/raw/coverage'
    for i in range(1,101):
        a,b = base/'image'/f'{i}.tif',base/'image'/f'{i}t.tif'
        m1,m2 = base/'mask'/f'{i}copy.tif',base/'mask'/f'{i}forged.tif'
        if not all(p.is_file() for p in [a,b,m1,m2]):
            if base.exists(): issues.append((f'COVERAGE {i}','paire ou masque manquant'))
            continue
        rows += [['COVERAGE',f'V{i:03d}',0,rel(a),'','','BASE','unknown'],['COVERAGE',f'V{i:03d}',1,rel(b),rel(m1),rel(m2),'BASE','unknown']]
    # Les fichiers MATLAB sont facultatifs ; ne pas deviner une variable ambiguë.
    try:
        from scipy.io import loadmat
        d=loadmat(base/'label/TFlabel.mat')
        arr=[np.asarray(v).ravel() for k,v in d.items() if not k.startswith('__') and np.asarray(v).size==100]
        if len(arr)==1 and np.isin(arr[0],np.arange(1,7)).all():
            types=['rotation','scaling','translation','illumination','free-form','combination']
            for r in rows:
                if r[0]=='COVERAGE': r[-1]=types[int(arr[0][int(r[1][1:])-1])-1]
    except (OSError,ValueError,NotImplementedError): pass
    return pd.DataFrame(rows,columns=COLS),pd.DataFrame(issues,columns=['path','problem'])

def read_rgb(path):
    img=cv2.imread(str(path),cv2.IMREAD_COLOR)
    if img is None: raise ValueError(f'Image illisible : {path}')
    return cv2.cvtColor(img,cv2.COLOR_BGR2RGB)

def binary_mask(path):

    # Lecture du masque original
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if m is None:
        raise ValueError(f"Masque illisible : {path}")

    # Supprimer le canal Alpha des masques binaires CoMoFoD
    if m.ndim == 3 and m.shape[2] == 4:

        if str(path).lower().endswith("_b.png"):
            m = cv2.cvtColor(m, cv2.COLOR_BGRA2BGR)
        elif np.all(m[:, :, 3] == 255):
            m = cv2.cvtColor(m, cv2.COLOR_BGRA2BGR)
        else:
            raise ValueError(f"Alpha à vérifier : {path}")

    # Vérifier les trois canaux BGR
    if m.ndim == 3:

        if m.shape[2] != 3:
            raise ValueError(f"Format non reconnu : {path}")

        if not np.array_equal(m[:, :, 0], m[:, :, 1]):
            raise ValueError(f"Masque coloré : {path}")

        if not np.array_equal(m[:, :, 1], m[:, :, 2]):
            raise ValueError(f"Masque coloré : {path}")

        # Conversion en niveaux de gris
        m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)

    # Vérifier que le masque est réellement binaire
    if m.ndim != 2 or not np.isin(
        np.unique(m), [0, 1, 255]
    ).all():
        raise ValueError(f"Masque non binaire : {path}")

    # Normalisation des valeurs entre 0 et 1
    m = (m > 0).astype(np.uint8)

    return m

def read_mask(root,row,shape):
    if int(row['label'])==0: return np.zeros(shape,np.uint8)
    m=binary_mask(root/row['mask'])
    if row['mask2']:
        b=binary_mask(root/row['mask2'])
        if b.shape!=m.shape: raise ValueError('Masques source/cible de tailles différentes')
        m=cv2.bitwise_or(m,b)
    if m.shape!=shape or not m.any(): raise ValueError('Masque vide ou non aligné')
    return m

def dhash(gray):
    small=cv2.resize(gray,(9,8),interpolation=cv2.INTER_AREA)
    return ''.join(str(int(x)) for x in (small[:,1:]>small[:,:-1]).ravel())

def audit(root,rows):
    ok, bad=[],[]
    cache={}
    for r in rows.to_dict('records'):
        try:
            img=read_rgb(root/r['image']); h,w=img.shape[:2]
            if r['dataset']=='CoMoFoD' and (h,w)!=(512,512): raise ValueError('dimensions inattendues pour Small')
            gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
            m=read_mask(root,r,(h,w))
            hist=cv2.calcHist([gray],[0],None,[256],[0,256]).ravel()/gray.size
            nonzero=hist[hist>0]
            r.update(width=w,height=h,channels=3,sha256=sha256(root/r['image']),pixel_hash=hashlib.sha256(str(img.shape).encode()+img.tobytes()).hexdigest(),dhash=dhash(gray),
                     mask_ratio=float(m.mean()),brightness=float(gray.mean()),contrast=float(gray.std()),entropy=float(-np.sum(nonzero*np.log2(nonzero))),
                     sharpness=float(cv2.Laplacian(gray,cv2.CV_64F).var()),edge_density=float((cv2.Canny(gray,100,200)>0).mean()),
                     texture=float(gray[m>0].std()) if m.any() else np.nan)
            ok.append(r)
        except (ValueError,OSError,cv2.error) as e: bad.append((r['image'],str(e)))
    columns=COLS+['width','height','channels','sha256','pixel_hash','dhash','mask_ratio','brightness','contrast','entropy','sharpness','edge_density','texture']
    return pd.DataFrame(ok,columns=columns),pd.DataFrame(bad,columns=['path','problem'])

def group_and_split(df,seed=42):
    """Fusion prudente des groupes proches ; exclut les recouvrements externes."""
    df=df.copy(); parent={g:g for g in df.group.unique()}; links=[]
    def find(g):
        while parent[g]!=g: g=parent[g]
        return g
    def union(a,b,reason):
        if a!=b:
            parent[find(b)]=find(a); links.append((a,b,reason))
    for _,part in df.groupby('pixel_hash'):
        ids=sorted(part.group.unique())
        for a,b in zip(ids,ids[1:]): union(a,b,'pixels identiques')
    base=df[(df.label==0)&(df.variant=='BASE')]
    for a,b in itertools.combinations(base.itertuples(),2):
        if a.group!=b.group and sum(x!=y for x,y in zip(a.dhash,b.dhash))<=5:
            union(a.group,b.group,'dHash proche (conservateur)')
    df['scene']=df.group.map(find)
    ext=set(df.loc[df.dataset=='COVERAGE','scene'])
    c=df[df.dataset=='CoMoFoD']
    # Ne garder que les groupes avec une paire de base et variantes O/F appariées.
    good_groups=set(c[c.variant=='BASE'].groupby('group').label.nunique().loc[lambda x:x==2].index)
    counts=c.groupby(['group','variant']).label.nunique()
    good_pairs=set(counts[counts==2].index)
    df['split']='excluded'
    df.loc[df.dataset=='COVERAGE','split']='external'
    eligible=c[c.group.isin(good_groups)&~c.scene.isin(ext)].copy()
    eligible=eligible[[ (g,v) in good_pairs for g,v in zip(eligible.group,eligible.variant) ]]
    ids=sorted(eligible.scene.unique())
    if len(ids)<10: raise ValueError('Pas assez de groupes CoMoFoD complets (minimum technique : 10).')
    train,rest=train_test_split(ids,test_size=.30,random_state=seed)
    val,test=train_test_split(rest,test_size=.50,random_state=seed)
    mapping={g:s for s,groups in [('train',train),('val',val),('test',test)] for g in groups}
    df.loc[eligible.index,'split']=eligible.scene.map(mapping)
    selected=df[df.split.isin(['train','val','test'])]
    assert selected.groupby('scene').split.nunique().max()==1
    assert selected.groupby('pixel_hash').split.nunique().max()==1
    assert not set(selected.scene)&ext
    return df,pd.DataFrame(links,columns=['group1','group2','reason'])

def preprocess(rgb,mask=None,size=256,mode='rgb'):
    if mode=='clahe':
        lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
        lab[:,:,0]=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(lab[:,:,0])
        rgb=cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)
    elif mode!='rgb': raise ValueError('Mode inconnu')
    h,w=rgb.shape[:2]; scale=size/max(h,w)
    nh,nw=max(1,round(h*scale)),max(1,round(w*scale))
    y,x=(size-nh)//2,(size-nw)//2
    image=np.zeros((size,size,3),np.float32)
    image[y:y+nh,x:x+nw]=cv2.resize(rgb,(nw,nh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)/255.0
    target=np.zeros((size,size),np.float32); valid=np.zeros_like(target)
    valid[y:y+nh,x:x+nw]=1
    if mask is not None: target[y:y+nh,x:x+nw]=cv2.resize(mask,(nw,nh),interpolation=cv2.INTER_NEAREST)
    return image.transpose(2,0,1),target[None],valid[None],(y,x,nh,nw,h,w)

def restore(prob,geo):
    y,x,nh,nw,h,w=geo
    return cv2.resize(prob[y:y+nh,x:x+nw],(w,h),interpolation=cv2.INTER_LINEAR)

class ImageDataset(Dataset):
    def __init__(self,root,df,size=256,mode='rgb',augment=False):
        self.root=root; self.rows=df.to_dict('records'); self.size=size; self.mode=mode; self.augment=augment
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]; img=read_rgb(self.root/r['image']); m=read_mask(self.root,r,img.shape[:2])
        x,y,v,_=preprocess(img,m,self.size,self.mode)
        if self.augment and random.random()<.5:
            x=x[:,:,::-1].copy(); y=y[:,:,::-1].copy(); v=v[:,:,::-1].copy()
        return torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(v)

class DoubleConv(nn.Module):
    def __init__(self,a,b):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU(),nn.Conv2d(b,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU())
    def forward(self,x): return self.layers(x)

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1=DoubleConv(3,16); self.e2=DoubleConv(16,32); self.e3=DoubleConv(32,64)
        self.bottom=DoubleConv(64,128); self.pool=nn.MaxPool2d(2)
        self.u3=nn.ConvTranspose2d(128,64,2,stride=2); self.d3=DoubleConv(128,64)
        self.u2=nn.ConvTranspose2d(64,32,2,stride=2); self.d2=DoubleConv(64,32)
        self.u1=nn.ConvTranspose2d(32,16,2,stride=2); self.d1=DoubleConv(32,16)
        self.out=nn.Conv2d(16,1,1)
    def forward(self,x):
        a=self.e1(x); b=self.e2(self.pool(a)); c=self.e3(self.pool(b)); z=self.bottom(self.pool(c))
        z=self.d3(torch.cat([self.u3(z),c],dim=1)); z=self.d2(torch.cat([self.u2(z),b],dim=1)); z=self.d1(torch.cat([self.u1(z),a],dim=1))
        return self.out(z)

def loss_fn(logits,mask,valid):
    bce=(nn.functional.binary_cross_entropy_with_logits(logits,mask,reduction='none')*valid).sum()/valid.sum().clamp_min(1)
    p=logits.sigmoid()*valid; y=mask*valid
    dice=(2*(p*y).sum((1,2,3))+1)/(p.sum((1,2,3))+y.sum((1,2,3))+1)
    return bce+1-dice.mean()

def predict_map(rgb,model,device,size=256,mode='rgb'):
    x,_,_,geo=preprocess(rgb,size=size,mode=mode)
    model.eval()
    with torch.no_grad(): p=model(torch.from_numpy(x[None]).to(device)).sigmoid()[0,0].cpu().numpy()
    return restore(p,geo)

def image_score(prob):
    flat=prob.ravel(); k=max(1,int(.01*len(flat)))
    return float(np.partition(flat,-k)[-k:].mean())

def pixel_metrics(prob,mask,threshold):
    p=prob>=threshold; m=mask>0
    tp=int((p&m).sum()); fp=int((p&~m).sum()); fn=int((~p&m).sum())
    return (2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.,tp/(tp+fp+fn) if tp+fp+fn else 1.,float(p.mean()))

def load_pipeline(root,device=None):
    device=device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config=json.loads((root/'models/pipeline_config.json').read_text(encoding='utf8'))
    path=root/'models'/config['checkpoint']
    if sha256(path)!=config['checkpoint_sha256']: raise ValueError('Checkpoint modifié')
    ckpt=torch.load(path,map_location=device,weights_only=True)
    if any(ckpt[k]!=config[k] for k in ['size','mode','manifest_sha256']): raise ValueError('Configuration incompatible')
    model=UNet().to(device); model.load_state_dict(ckpt['weights']); model.eval()
    return model,config,device

def infer(rgb,model,config,device):
    prob=predict_map(rgb,model,device,config['size'],config['mode'])
    score=image_score(prob); label=int(score>=config['image_threshold'])
    return score,label,(prob>=config['pixel_threshold']).astype(np.uint8),prob

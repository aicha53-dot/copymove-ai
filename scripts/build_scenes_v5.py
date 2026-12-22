"""Build V5 from locked V2. No model or predictions loaded. Run from project root."""
from pathlib import Path
from itertools import combinations
import hashlib
import json
import numpy as np
import pandas as pd

old = Path('data/processed/v2')
out = Path('data/processed/v5')
audit = Path('results/scene_v5')
audit.mkdir(exist_ok=True)
out.mkdir(exist_ok=True)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(frame,path):
    frame.to_csv(path,index=False,lineterminator='\n')

def require(ok,reason):
    if not ok:
        raise ValueError(reason)

def read(path):
    return pd.read_csv(path,keep_default_na=False,dtype=str)

locks = json.loads(Path('results/data_audit/manifest_sha256.json').read_text())
for name,digest in locks.items():
    require(sha(old/name)==digest,name)
d = read(old/'unified_v2.csv').rename(columns={'scene_id':'old_scene','split':'old_split'})
require(d.sample_id.is_unique,'duplicate sample')
active = d[d.old_split!='excluded']
links = read(Path('scripts/scene_links_v5.csv'))
parent = {s:s for s in d.old_scene}
def root(s):
    while s!=parent[s]:
        s = parent[s]
    return s

def union(a,b):
    a,b = sorted([root(a),root(b)])
    parent[b] = a

for field in ['group_id','image_sha256','pixel_hash']:
    for _,g in active[['old_scene',field]].drop_duplicates().groupby(field):
        if len(g)>1:
            for s in g.old_scene:
                union(g.old_scene.iloc[0],s)
for r in links.itertuples():
    require(r.decision in ('confirmed','guard','reject'),'decision')
    if r.decision!='reject':
        union(r.left,r.right)
d['scene_id'] = d.old_scene.map(root)
d['split'] = 'excluded'
d['fold'] = '-'
mask = d.old_split!='excluded'
for scene,g in d[mask].groupby('scene_id'):
    roles = set(g.old_split.replace({'val':'train','robustness':'test'}))
    role = 'quarantine' if len(roles)>1 else roles.pop()
    if role=='train':
        role = 'development' if set(g.dataset)=={'CoMoFoD'} else 'auxiliary'
    if role in ('test','reserve','external'):
        role = 'historical_'+role
    d.loc[g.index,'split'] = role
require(set(d.loc[d.split.isin(['development','auxiliary']),'old_split'])<= {'train','val'},'test contamination')
require(set(d.loc[d.split.str.startswith('historical'),'old_split'])<= {'test','robustness','external','reserve'},'train recycled')
a = d[d.split=='development']
p = a[(a.variant=='BASE')&(a.label=='1')].copy()
p['size_bin'] = pd.cut(p.mask_area_ratio.astype(float),[0,.02,.05,1],labels=['small','mid','large'])
features = pd.concat([pd.crosstab(p.scene_id,p.transformation),pd.crosstab(p.scene_id,p.size_bin)],axis=1)
features['pairs'] = features.sum(axis=1)/2
require(features['pairs'].sum()==len(p) and len(features)>=15,'insufficient groups')
X = features.to_numpy(float)
ids = features.index.to_numpy()
rng = np.random.default_rng(42)
def cost(idx,frac):
    target = X.sum(0)*frac
    diff = (X[idx].sum(0)-target)/np.maximum(target,1)
    return diff@diff+15*diff[-1]**2

# Fixed-size folds, matched counts of pairs and distributions of transformations and mask areas.
def candidate():
    return np.array_split(rng.permutation(len(ids)),3)
folds = min((candidate() for _ in range(15000)),key=lambda z:sum(cost(i,1/3) for i in z))
checks,counts = [],[]
def verify(tag,frame,field):
    sets = dict(tuple(frame.groupby(field)))
    for l,r in combinations(sorted(sets),2):
        row = dict(scope=tag,left=l,right=r)
        for k in ['scene_id','old_scene','group_id','original_id','image_sha256','pixel_hash','sample_id']:
            common = set(sets[l][k])&set(sets[r][k])
            row[k] = len(common)
            require(not common,(tag,l,r,k,sorted(common)[:3]))
        checks.append(row)

for k,idx in enumerate(folds,1):
    d.loc[d.scene_id.isin(ids[idx])&mask,'fold'] = str(k)
verify('partitions',d[mask],'split')
verify('outer',d[d.split=='development'],'fold')
allowed = set(read(old/'experiment_A.csv').variant)
calibrated = set()
for k,idx in enumerate(folds,1):
    remaining = sorted(set(range(len(ids)))-set(idx)-calibrated)
    n = 4
    inner = min(combinations(remaining,n),key=lambda z:cost(list(z),n/len(ids)))
    calibrated.update(inner)
    f = d[d.split=='development'].copy()
    f['role'] = np.select([f.fold==str(k),f.scene_id.isin(ids[list(inner)])],['outer','calibration'],default='fit')
    verify('fold_'+str(k),f,'role')
    require(set(f.role)=={'fit','calibration','outer'},'missing role')
    d.loc[f.index,'role_'+str(k)] = f.role
    for role,g in f.groupby('role'):
        h = g[g.variant.isin(allowed)] if role=='fit' else g[g.variant=='BASE']
        require(h.groupby(['group_id','variant']).label.apply(lambda y:sorted(y)==['0','1']).all(),'unpaired')
        require(len(h)==g.group_id.nunique()*2*(len(allowed) if role=='fit' else 1),'missing rows')
        h = h.drop(columns=[c for c in h if c.startswith('role_')]).copy()
        h['split'] = {'fit':'train','calibration':'val','outer':'outer'}[role]
        save(h,out/f'fold{k}_{role}.csv')
        pos = h[(h.label=='1')&(h.variant=='BASE')]
        counts.append(dict(fold=k,role=role,scenes=h.scene_id.nunique(),pairs=h.group_id.nunique(),
                           rows=len(h),negative=(h.label=='0').sum(),positive=(h.label=='1').sum(),
                           **pos.transformation.value_counts().to_dict(),
                           **p[p.scene_id.isin(h.scene_id)].size_bin.value_counts().to_dict()))
require(d.loc[d.split=='development',['role_1','role_2','role_3']].eq('outer').sum(axis=1).eq(1).all(),'outer coverage')
save(d,out/'unified_v5.csv')
for role,g in d.groupby('split'):
    save(g,out/(role+'.csv'))
save(pd.DataFrame(checks),audit/'intersections.csv')
save(pd.DataFrame(counts).fillna(0),audit/'folds.csv')
def table(fields):
    return d.groupby(fields).agg(rows=('sample_id','size'),pairs=('group_id','nunique'),
        old_scenes=('old_scene','nunique'),components=('scene_id','nunique'),
        positives=('label',lambda y:(y=='1').sum())).reset_index()
save(table(['dataset','old_split','split']),audit/'transitions.csv')
save(table(['dataset','old_scene','old_split','scene_id','split','fold']),audit/'mapping.csv')
totals = table(['dataset','split'])
save(totals,audit/'partitions.csv')
print(totals.to_string(index=False))
print(pd.DataFrame(counts).to_string(index=False))
paths = list(out.glob('*.csv'))+list(audit.glob('*.csv'))+[Path('scripts/scene_links_v5.csv'),
         Path(__file__),Path('scripts/scene_scan_v5.py'),old/'unified_v2.csv']
(audit/'sha256.json').write_text(json.dumps({f.relative_to(Path.cwd()).as_posix() if f.is_absolute()
    else f.as_posix():sha(f) for f in sorted(paths)},indent=2),encoding='utf8')


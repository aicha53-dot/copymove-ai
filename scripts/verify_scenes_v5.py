"""Independent on-disk checks for the V5 scene manifests."""
from pathlib import Path
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import pandas as pd

base = Path('data/processed/v5')
audit = Path('results/scene_v5')
def read(p):
    return pd.read_csv(p,dtype=str,keep_default_na=False).set_index('sample_id').sort_index()
def check(item):
    path,expected = item
    with open(path,'rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=expected:
            raise ValueError(path)
def disjoint(parts):
    for a,b in combinations(parts,2):
        assert a.index.intersection(b.index).empty
        for k in ['scene_id','old_scene','group_id','original_id','image_sha256','pixel_hash']:
            assert not set(a[k]).intersection(b[k]),k

if not __debug__:
    raise RuntimeError('Run without -O')
lock = json.loads((audit/'sha256.json').read_text())
for pair in lock.items():
    check(pair)
d = read(base/'unified_v5.csv')
old = read('data/processed/v2/unified_v2.csv').rename(columns={'scene_id':'old_scene','split':'old_split'})
pd.testing.assert_frame_equal(old,d[old.columns])
assert d.index.is_unique
parts = []
for role,g in d.groupby('split'):
    pd.testing.assert_frame_equal(g,read(base/(role+'.csv')))
    if role!='excluded':
        parts.append(g)
disjoint(parts)
active = d[d.split!='excluded']
assert active[active.split.isin(['development','auxiliary'])].old_split.isin(['train','val']).all()
assert active[active.split.str.startswith('historical')].old_split.isin(['test','robustness','external','reserve']).all()
mapping = active.groupby('old_scene').scene_id.first()
for r in pd.read_csv('scripts/scene_links_v5.csv').itertuples():
    if r.decision!='reject':
        assert mapping[r.left]==mapping[r.right]
dev = d[d.split=='development']
outer,cal = [],[]
for k in range(1,4):
    blocks = []
    for role,split in [('fit','train'),('calibration','val'),('outer','outer')]:
        df = read(base/f'fold{k}_{role}.csv')
        desired = dev[dev[f'role_{k}']==role]
        variants = ['BASE','BC2','CA2','CR2','IB2','JC5','NA2'] if role=='fit' else ['BASE']
        desired = desired[desired.variant.isin(variants)].assign(split=split,role=role)
        pd.testing.assert_frame_equal(df,desired[df.columns])
        assert df.label.value_counts().to_dict()=={'0':len(df)//2,'1':len(df)//2}
        blocks.append(df)
    disjoint(blocks)
    assert set(pd.concat(blocks).scene_id)==set(dev.scene_id)
    outer.append(blocks[2])
    cal.append(blocks[1])
disjoint(outer)
disjoint(cal)
assert pd.concat(outer).sort_index().index.equals(dev[dev.variant=='BASE'].index)
report = dict(locked_files=len(lock),rows=len(d),active=len(active),components=active.scene_id.nunique(),
              development=dev.scene_id.nunique(),outer_rows=sum(map(len,outer)),overlaps=0)
for name in ['image','mask']:
    col = 'image_path' if name=='image' else 'mask_union_path'
    pairs = active[[col,name+'_sha256']].drop_duplicates()
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(check,pairs.itertuples(index=False,name=None)))
    report[name+'_hashes']=len(pairs)
print(report)
(audit/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf8')


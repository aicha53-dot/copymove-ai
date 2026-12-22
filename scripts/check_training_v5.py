"""Read-only audit of the six V5 fits before accessing external predictions."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import torch
from src.dataset_v5 import manifest,sha,require
from scripts.train_v5 import OUT,choose,CFG

lock = json.loads((OUT/'frozen.json').read_text())
require(len(lock['runs'])==6 and lock['seconds']<=1800,'budget')
for info in lock['runs']:
    cfg = info['config']
    tag = cfg['tag']
    folder = OUT/tag
    require(all(cfg[k]==v for k,v in CFG.items()),tag)
    require(sha(info['path'])==info['sha256'],tag)
    ck = torch.load(info['path'],map_location='cpu',weights_only=True)
    require(ck['config']==cfg and ck['thresholds']==info['thresholds'],tag)
    require(all(torch.isfinite(t).all() for t in ck['weights'].values()),tag)
    hist = pd.read_csv(folder/'history.csv',float_precision='round_trip')
    require(np.isfinite(hist.to_numpy()).all(),tag)
    for prefix in ['','val_']:
        require(np.allclose(hist[prefix+'loss'],hist[prefix+'pixel_bce']+.5*hist[prefix+'image_bce']+
                            hist[prefix+'dice_loss'],atol=1e-6),tag)
    threshold = float('inf')
    patience = 0
    for row in hist.itertuples():
        if threshold-row.val_loss>=.001:
            best = row.epoch
            threshold = row.val_loss
            patience = 0
        else:
            patience += 1
        if row.epoch>=4 and patience>=3:
            break
    require(row.epoch==len(hist)==info['epochs'] and (len(hist)==8 or patience>=3),tag)
    require(best==info['best_epoch']==ck['epoch'],tag)
    grid = pd.read_csv(folder/'grid.csv',float_precision='round_trip')
    require(len(grid)==255 and not grid.duplicated(['image','pixel']).any(),tag)
    require(choose(grid)==(info['thresholds'],info['admissible']),tag)
    scores = pd.read_csv(folder/'scores.csv')
    d = manifest(cfg['fold'],'calibration')
    require(scores.sample_id.tolist()==d.sample_id.tolist(),tag)
    feasible = grid[(grid.fpr<=.25+1e-12)&(grid.recall>=.5-1e-12)]
    print(tag,best,info['thresholds'],feasible.image.nunique(),'admissible image thresholds')
print('Frozen SHA256',sha(OUT/'frozen.json'))


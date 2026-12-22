"""Standalone single-image inference, separate from the FastAPI service."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from .pipeline import sha256
from .dataset_v2 import transform
from .forensic_v3 import load_model

ROOT=Path(__file__).resolve().parents[1]


def open_candidate(config=ROOT/'configs/training_v3/frozen_A.json',device='cpu'):
    lock=json.loads(Path(config).read_text())
    path=ROOT/lock['weights']
    if sha256(path)!=lock['sha256']:
        raise ValueError('Weight digest mismatch')
    model,cfg,th=load_model(path,device)
    if cfg!=lock['config'] or th!=lock['thresholds']:
        raise ValueError('Model config mismatch')
    return model,cfg,th


@torch.inference_mode()
def infer_rgb(rgb,model,cfg,thresholds):
    if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3:
        raise ValueError('RGB uint8 required')
    h,w=rgb.shape[:2]
    size=cfg['size']
    x,_,v=transform(rgb,np.zeros((h,w),np.uint8),cfg['mode'],size)
    device=next(model.parameters()).device
    logits,score=model(x[None].to(device),v[None].to(device))
    prob=logits[0,0].sigmoid().cpu().numpy()
    y,x=np.where(v[0].numpy()>0)
    prob=cv2.resize(prob[y.min():y.max()+1,x.min():x.max()+1],(w,h),interpolation=cv2.INTER_LINEAR)
    score=score.sigmoid().item()
    return score,int(score>=thresholds[0]),(prob>=thresholds[1]).astype('uint8'),prob

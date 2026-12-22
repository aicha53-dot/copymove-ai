"""Manifest V2 loader. Legacy ImageDataset remains untouched."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from .pipeline import preprocess, read_rgb, ImageDataset

CFG=json.loads((Path(__file__).resolve().parents[1]/'configs/data_v2.json').read_text())['preprocessing']


def transform(rgb,mask,mode='rgb',size=256,flip=False):
    if mask.ndim!=2 or mask.shape!=rgb.shape[:2] or not np.isin(mask,[0,1]).all():
        raise ValueError('Invalid mask grid')
    if mode=='gaussian':
        rgb=cv2.GaussianBlur(rgb,(3,3),0.8)
    elif mode=='median':
        rgb=cv2.medianBlur(rgb,3)
    elif mode=='bilateral':
        rgb=cv2.bilateralFilter(rgb,5,25,25)
    elif mode=='nlm':
        rgb=cv2.fastNlMeansDenoisingColored(rgb,None,3,3,7,21)
    elif mode not in ('rgb','clahe'):
        raise ValueError(mode)
    x,y,v,_=preprocess(rgb,mask,size,'clahe' if mode=='clahe' else 'rgb')
    if flip:
        x,y,v=(a[:,:,::-1].copy() for a in (x,y,v))
    if mask.any() and not y.any():
        raise ValueError('Mask lost during nearest resize')
    return tuple(torch.from_numpy(a) for a in (x,y,v))


class ImageDatasetV2(ImageDataset):
    def __init__(self,root,df,size=CFG['size'],mode='rgb',augment=False):
        if df.empty or not df.annotation_status.eq('validated').all() or not df.label.isin([0,1]).all():
            raise ValueError('No usable data or excluded record')
        if not df.split.isin(['train','val','test','robustness','reserve','external']).all():
            raise ValueError('Invalid split')
        if not df.loc[df.dataset=='COVERAGE','split'].eq('external').all():
            raise ValueError('COVERAGE is external only')
        if augment and not df.split.eq('train').all():
            raise ValueError('Training only')
        super().__init__(Path(root),df,size,mode,augment)

    def __getitem__(self,i):
        r=self.rows[i]
        rgb=read_rgb(self.root/r['image_path'])
        mask=cv2.imread(str(self.root/r['mask_union_path']),cv2.IMREAD_UNCHANGED)
        if mask is None or bool(mask.any())!=bool(r['label']) or rgb.shape[:2]!=(r['height'],r['width']):
            raise ValueError(r['sample_id'])
        x,y,v=transform(rgb,mask,self.mode,self.size,self.augment and torch.rand(()).item()<CFG['train_flip'])
        return x,y,v,torch.tensor(r['label'],dtype=torch.long)


def balanced_weights(train):
    if not train.split.eq('train').all() or train.dataset.eq('COVERAGE').any():
        raise ValueError('train only')
    counts=train.groupby(['dataset','label']).sample_id.transform('size')
    return torch.tensor((1/counts).to_numpy(),dtype=torch.double)

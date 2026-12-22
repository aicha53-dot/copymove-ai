"""Adaptateurs web : mêmes modèles, paramètres et prétraitements que les notebooks."""
import csv
import json
from pathlib import Path
from functools import lru_cache
from threading import Lock
from time import perf_counter
import cv2
import numpy as np
from src import sift_detector as sd

LOCK = Lock()

def unet_available(root):
    # Le chemin de poids est fixé par le projet, jamais fourni par le client.
    return (root/'models/pipeline_config.json').is_file() and (root/'models/unet_rgb.pth').is_file()

@lru_cache(maxsize=1)
def load_unet(root):
    from src import pipeline as pl
    cfg = json.loads((root/'models/pipeline_config.json').read_text(encoding='utf8'))
    if cfg['checkpoint'] != 'unet_rgb.pth' or cfg['mode'] != 'rgb':
        raise ValueError('Configuration U-Net inattendue')
    return pl.load_pipeline(root)

def analyse_unet(rgb, root):
    from src import pipeline as pl
    import torch
    with LOCK:
        model, cfg, device = load_unet(root)
        if device.type == 'cuda': torch.cuda.synchronize()
        start = perf_counter()
        score, pred, mask, _ = pl.infer(rgb, model, cfg, device)
        if device.type == 'cuda': torch.cuda.synchronize()
        ms = 1000*(perf_counter()-start)
    overlay=rgb.copy(); zone=mask>0
    overlay[zone]=(0.55*rgb[zone]+0.45*np.array([255,0,0])).astype(np.uint8)
    return {'modele':'U-Net RGB','prediction':int(pred), 'decision':'Copy-Move suspecte' if pred else 'Copy-Move non detectee',
            'score_image':float(score),'seuil_image':float(cfg['image_threshold']), 'seuil_pixel':float(cfg['pixel_threshold']),
            'surface_masque_pct':float(100*mask.mean()),'dimensions':{'hauteur':rgb.shape[0],'largeur':rgb.shape[1]},
            'latence_detecteur_ms':round(ms,3),'device':str(device), 'avertissement':'Score top 1 % des pixels, non calibré ; masque indicatif.'}, mask, overlay

def pack(report, mask, overlay, png64):
    return {'report':report,'mask_png':png64(mask*255),'overlay_png':png64(cv2.cvtColor(overlay,cv2.COLOR_RGB2BGR))}

def explain_sift(rgb, config_path, png64, report):
    cfg=json.loads(Path(config_path).read_text(encoding='utf8'))
    features=sd.extract_features(rgb,cfg['max_side'],cfg['nfeatures'])
    gray,kp,neighbors=features
    score,_,accepted,count=sd.from_features(features,rgb.shape,cfg['ratio'],cfg['min_distance'],cfg['ransac_px'])
    if score != report['score_correspondances'] or count != report['correspondances_candidates']:
        return {'available':False,'note':'Recalcul non identique : visualisation non affichée.'}
    canvas=cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),(gray.shape[1],gray.shape[0]))
    points=cv2.drawKeypoints(canvas,kp,None,color=(40,210,185),flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    lines=canvas.copy()
    for i,j in accepted:
        a=tuple(round(v) for v in kp[i].pt); b=tuple(round(v) for v in kp[j].pt)
        cv2.line(lines,a,b,(40,205,255),1,cv2.LINE_AA)
        for p in (a,b): cv2.circle(lines,p,3,(70,230,120),-1,cv2.LINE_AA)
    return {'available':True,'keypoints':len(kp),'candidates':count,'accepted':score,'points_png':png64(points),'matches_png':png64(lines)}

def previews(rgb,png64):
    h,w=rgb.shape[:2]; scale=min(1,512/max(h,w))
    gray=cv2.cvtColor(cv2.resize(rgb,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2GRAY)
    imgs={'gray':gray,'equalization':cv2.equalizeHist(gray),'clahe':cv2.createCLAHE(2.,(8,8)).apply(gray),'gaussian':cv2.GaussianBlur(gray,(5,5),0),'median':cv2.medianBlur(gray,5),'bilateral':cv2.bilateralFilter(gray,9,75,75)}
    return {'images':{k:png64(v) for k,v in imgs.items()},'histogram':np.bincount(gray.ravel(),minlength=256).tolist()}

def science(root):
    # Liste fermée : aucun chemin utilisateur, aucun fichier brut ni prédiction individuelle.
    def read(name):
        p=root/'results'/name
        if not p.is_file(): return []
        with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
    def cm(name):
        counts=[[0,0],[0,0]]
        rows=read(name)
        for r in rows:
            if r.get('label') in ('0','1') and r.get('pred') in ('0','1'):
                counts[int(r['label'])][int(r['pred'])]+=1
        return counts if sum(map(sum,counts)) else None
    errors={}
    for r in read('sift_error_analysis.csv'):
        k=r.get('error_type','non renseigné'); errors[k]=errors.get(k,0)+1
    return {'classes':read('class_distribution.csv'),'degradation':read('degradation_summary.csv'),
            'history':read('history_rgb.csv'),'metrics':read('comparison_unet_sift.csv'),
            'confusion':{'U-Net':cm('predictions_internal.csv'),'SIFT':cm('sift_predictions_internal.csv')},'errors':errors}

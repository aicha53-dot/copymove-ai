"""Local V3 extension. Existing V2 routes and historical files remain unchanged."""
import base64
import csv
import hashlib
import json
import logging
from functools import lru_cache
from threading import Lock
from time import perf_counter
from typing import Literal

import cv2
import numpy as np
import torch
from fastapi import HTTPException, Request
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
from app import api as v2
from app.analysis_v2 import pack
from src.forensic_v3 import load_model
from src.infer_v3 import infer_rgb
from src.dataset_v2 import transform

app = v2.app
ROOT = v2.ROOT
TAGS = ('M2_42','M3_42','M4_42','M5_42','M2_42_jpeg85','M3_42_jpeg85','M4_42_jpeg85','M5_42_jpeg85')
CHOICE = Literal['sift','M2_42','M3_42','M4_42','M5_42','M2_42_jpeg85','M3_42_jpeg85','M4_42_jpeg85','M5_42_jpeg85']
PARTS = {'test':48,'robustness':1152,'external':182,'reserve':326}
NOTE = 'Prototype académique : une suspicion ou son absence ne prouve pas une falsification ni une authenticité. SIFT est une aide, pas une expertise certifiée. Les réseaux profonds sont expérimentaux.'
LOCK = Lock()
LOG = logging.getLogger(__name__)


def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def freeze():
    p = ROOT/'results/evaluation_v4/frozen_protocol.json'
    f = read_json(p)
    if f['primary'] != 'M4_42': raise ValueError('Unexpected frozen candidate')
    for rel, digest in f['code'].items():
        file = (ROOT/rel).resolve()
        if not file.is_relative_to(ROOT.resolve()) or sha(file)!=digest: raise ValueError('Inference code drift')
    if sha(ROOT/'models/sift_config.json') != f['models']['M1']['config_sha256']: raise ValueError('SIFT config drift')
    return f


def checkpoint(tag, f):
    if tag not in TAGS: raise ValueError('Unknown model')
    entry=f['models'][tag]
    family='v3_01' if tag in ('M2_42','M4_42') else 'v3_02_enriched'
    expected=f'results/training_v3/{family}/{tag}/best.pt'
    if entry['weights']!=expected: raise ValueError('Unexpected weight path')
    p=(ROOT/expected).resolve()
    if not p.is_relative_to(ROOT.resolve()) or sha(p)!=entry['sha256']: raise ValueError('Checkpoint digest mismatch')
    return p, entry


@lru_cache(maxsize=2)
def cached_net(path, digest, device):
    return load_model(path, device)


def load_frozen(tag, f):
    p,e=checkpoint(tag,f)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model,cfg,th=cached_net(p,e['sha256'],device)
    if cfg!=e['config'] or list(th)!=e['thresholds'] or cfg['tag']!=tag: raise ValueError('Frozen model configuration mismatch')
    return model,cfg,th,e['sha256'],device


def gradcam(rgb, model, cfg):
    x,_,v=transform(rgb,np.zeros(rgb.shape[:2],np.uint8),cfg['mode'],cfg['size'])
    device=next(model.parameters()).device
    saved={}
    def hook(mod,inp,out): saved['a']=out
    handle=model.bottom.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            _,score=model(x[None].to(device).requires_grad_(True),v[None].to(device))
            a=saved['a']; g=torch.autograd.grad(score.sum(),a)[0]
            cam=(g.mean((2,3),keepdim=True)*a).sum(1,keepdim=True).relu()
            cam=torch.nn.functional.interpolate(cam,size=(cfg['size'],cfg['size']),mode='bilinear',align_corners=False)[0,0].detach().cpu().numpy()
        ys,xs=np.where(v[0].numpy()>0)
        cam=cv2.resize(cam[ys.min():ys.max()+1,xs.min():xs.max()+1],(rgb.shape[1],rgb.shape[0]))
        cam-=cam.min(); cam/=max(float(cam.max()),1e-12)
        heat=cv2.applyColorMap((cam*255).astype(np.uint8),cv2.COLORMAP_JET)
        bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        return v2.png64(cv2.addWeighted(bgr,.65,heat,.35,0))
    finally: handle.remove()


def analyze(data, tag, details):
    # Reuse the established validation, size, temporary-file and SIFT contracts.
    # A deep comparison always includes the SIFT reference.
    with LOCK:
        start=perf_counter()
        try: f=freeze()
        except (OSError,ValueError,KeyError,TypeError) as exc:
            LOG.warning('Frozen protocol unavailable: %s',type(exc).__name__)
            raise HTTPException(503,'Protocole figé absent ou modifié. Vérifier les artefacts locaux.') from exc
        if tag!='sift':
            try: net,cfg,th,digest,device=load_frozen(tag,f)
            except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
                LOG.warning('Frozen checkpoint unavailable: %s',type(exc).__name__)
                raise HTTPException(503,'Checkpoint figé absent, incompatible ou modifié.') from exc
        result=v2.analyse_bytes(data,'sift',details)
        result['models'][0]['report'].update(role='assistance_classique',device='cpu',avertissement=NOTE)
        if tag!='sift':
            try:
                bgr=cv2.imdecode(np.frombuffer(base64.b64decode(result['original_png']),np.uint8),cv2.IMREAD_COLOR)
                rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                if device=='cuda': torch.cuda.synchronize()
                t=perf_counter(); score,pred,mask,_=infer_rgb(rgb,net,cfg,th)
                if device=='cuda': torch.cuda.synchronize()
                ms=(perf_counter()-t)*1000
                if mask.shape!=rgb.shape[:2] or not np.isfinite(score): raise ValueError('Invalid output')
                overlay=rgb.copy(); zone=mask>0
                overlay[zone]=(.55*rgb[zone]+.45*np.array([255,0,0])).astype(np.uint8)
                report=dict(modele=tag,role='controle_jpeg' if 'jpeg' in tag else 'deep_learning_experimental',prediction=int(pred),decision='Copy-Move suspectée' if pred else 'Copy-Move non détectée',score_image=float(score),seuil_image=float(th[0]),seuil_pixel=float(th[1]),surface_masque_pct=float(100*mask.mean()),dimensions=dict(hauteur=rgb.shape[0],largeur=rgb.shape[1]),latence_detecteur_ms=round(ms,3),device=device,checkpoint_sha256=digest,pretraitement=cfg['mode'],resolution=cfg['size'],avertissement=NOTE+' Score non calibré ; masque indépendant du seuil image.')
                if tag=='M4_42': report['limite_validation_finale']='FPR 100 % sur le test interne et COVERAGE ; ne pas utiliser seul pour décider.'
                entry=pack(report,mask,overlay,v2.png64)
                if details: entry['gradcam_png']=gradcam(rgb,net,cfg)
                result['models'].append(entry)
            except Exception as exc:
                LOG.exception('V3 inference failed')
                raise HTTPException(500,'Inférence expérimentale indisponible.') from exc
        return {**result,'report':result['models'][0]['report'],'primary_scientific':'M4_42','default_assistance':'SIFT + RANSAC','warning':NOTE,'latency_server_ms':round(1000*(perf_counter()-start),3)}


@app.get('/v3',include_in_schema=False)
def interface_v3():
    return FileResponse(ROOT/'app/index_v3.html',media_type='text/html',headers={'Content-Security-Policy':"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'"})


@app.get('/api/v3/health')
def health_v3():
    try:
        f=freeze(); models={}
        for tag in TAGS:
            try: checkpoint(tag,f); models[tag]=True
            except (OSError,ValueError,KeyError,TypeError): models[tag]=False
        return {'status':'ok' if all(models.values()) else 'degraded','models':models,'device':'cuda' if torch.cuda.is_available() else 'cpu','primary':'M4_42','warning':NOTE}
    except (OSError,ValueError,KeyError,TypeError) as exc: raise HTTPException(503,'Protocole figé non disponible.') from exc


@app.post('/api/v3/analyze',openapi_extra={'requestBody':{'required':True,'content':{'application/octet-stream':{'schema':{'type':'string','format':'binary'}}}}})
async def analyze_v3(request:Request, model:CHOICE='sift', details:bool=False):
    if request.headers.get('content-type','').split(';')[0].strip().lower()!='application/octet-stream': raise HTTPException(415,'Envoyer les octets de l’image.')
    data=bytearray()
    async for chunk in request.stream():
        if len(data)+len(chunk)>v2.MAX_BYTES: raise HTTPException(413,'Fichier trop volumineux (10 Mio maximum).')
        data.extend(chunk)
    if not data: raise HTTPException(400,'Fichier vide.')
    return await run_in_threadpool(analyze,bytes(data),model,details)


@app.get('/api/v3/metrics')
def metrics_v3():
    try:
        status=read_json(ROOT/'results/evaluation_v4/status.json')
        if status['status']!='complete' or status['primary']!='M4_42' or status['partition_sizes']!=PARTS or status['model_count']!=10: raise ValueError('Incomplete evaluation')
        with (ROOT/'results/evaluation_v4/summary.csv').open(encoding='utf-8-sig',newline='') as fh:
            fields=('accuracy','f1','dice','iou','fpr','gated_dice'); rows=[]
            for r in csv.DictReader(fh):
                if r['partition'] not in PARTS or r['model'] not in ('M0','M1',*TAGS): raise ValueError('Invalid metrics')
                vals={k:float(r[k]) for k in fields}
                if not all(np.isfinite(v) and 0<=v<=1 for v in vals.values()): raise ValueError('Invalid metric value')
                rows.append(dict(partition=r['partition'],model=r['model'],**vals))
            if len(rows)!=40 or len({(r['partition'],r['model']) for r in rows})!=40: raise ValueError('Incomplete rows')
        return {'rows':rows,'partition_sizes':PARTS,'primary':'M4_42','limitations':status['limitations'],'warning':NOTE}
    except (OSError,ValueError,KeyError,TypeError) as exc: raise HTTPException(503,'Résultats agrégés incomplets ou invalides.') from exc

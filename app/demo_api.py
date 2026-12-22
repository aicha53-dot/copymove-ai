"""Local demonstration using the frozen first fold."""
import base64
import json
import logging
from functools import lru_cache
from hashlib import sha256
from threading import Lock
from time import perf_counter
from typing import Literal

import cv2
import numpy as np
import torch
from fastapi import Request, HTTPException
from starlette.concurrency import run_in_threadpool

from app.api_final import app
from app import api
from src.forensic_v3 import load_model
from src.infer_v3 import infer_rgb

ROOT = api.ROOT
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
LOCK = Lock()
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.set_num_threads(2)
cv2.setNumThreads(4)


@lru_cache(maxsize=3)
def verified(tag, path, stamp, lock_stamp):
    frozen = json.loads((ROOT/'results/training_v5/frozen.json').read_text())
    digest = sha256(path.read_bytes()).hexdigest()
    if tag == 'SIFT':
        if digest != frozen['sift']:
            raise ValueError(tag)
        return None
    run = next(r for r in frozen['runs'] if ROOT/r['path'] == path)
    if digest != run['sha256']:
        raise ValueError(tag)
    net, cfg, thresholds = load_model(path, DEVICE)
    if cfg != run['config'] or thresholds != run['thresholds']:
        raise ValueError(tag)
    return net.to(memory_format=torch.channels_last), cfg, thresholds


def detector(tag):
    path = api.CONFIG if tag == 'SIFT' else ROOT/f'results/training_v5/{tag}_fold1/best.pt'
    try:
        return verified(tag, path, path.stat().st_mtime_ns,
                        (ROOT/'results/training_v5/frozen.json').stat().st_mtime_ns)
    except Exception as exc:
        raise HTTPException(503, f'{tag} indisponible, vérifier les fichiers V5.') from exc


@app.get('/api/demo')
def available():
    status = {}
    with LOCK:
        for tag in ('SIFT', 'M2', 'M4'):
            try:
                detector(tag)
                status[tag] = True
            except HTTPException:
                status[tag] = False
    return status


def analyze(data, model, details):
    with LOCK:
        detector('SIFT')
        result = api.analyse_bytes(data, 'sift', details)
        entries = {'SIFT': result.pop('models')[0]}
        output = {k: result[k] for k in ('original_png','preprocessing','explanation') if k in result}
        errors = {}
        if model != 'SIFT':
            raw = np.frombuffer(base64.b64decode(output['original_png']), np.uint8)
            rgb = cv2.cvtColor(cv2.imdecode(raw, 1), cv2.COLOR_BGR2RGB)
            for tag in (('M2','M4') if model == 'all' else (model,)):
                try:
                    net, cfg, th = detector(tag)
                    start = perf_counter()
                    score, pred, mask, prob = infer_rgb(rgb, net, cfg, th)
                    ms = (perf_counter()-start)*1000
                    if mask.shape != rgb.shape[:2] or not np.isfinite(score) or not np.isfinite(prob).all():
                        raise ValueError(tag)
                    overlay = rgb.copy()
                    zone = mask > 0
                    overlay[zone] = .55*rgb[zone]+.45*np.array([255,0,0])
                    report = dict(modele=tag, pli=1, prediction=pred, device=DEVICE,
                                  seuil_image=th[0], seuil_pixel=th[1], latence_detecteur_ms=ms)
                    entries[tag] = api.v2.pack(report, mask, overlay, api.png64)
                except Exception:
                    logging.exception('Inférence %s', tag)
                    errors[tag] = 'Résultat non concluant. Vérifier le checkpoint et le périphérique.'
        return dict(**output, entries=entries, errors=errors)


@app.post('/api/demo')
async def demo(request: Request, model: Literal['SIFT','M2','M4','all']='SIFT', details: bool=False):
    if request.headers.get('content-type') != 'application/octet-stream':
        raise HTTPException(415, 'Envoyer une image binaire.')
    data = bytearray()
    async for chunk in request.stream():
        if len(data)+len(chunk) > api.MAX_BYTES:
            raise HTTPException(413, 'Maximum 10 Mio.')
        data.extend(chunk)
    return await run_in_threadpool(analyze, bytes(data), model, details)

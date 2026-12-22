"""API REST locale : appelle le détecteur SIFT déjà évalué, sans réentraînement."""
import base64
import csv
import io
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, HTTPException, Request
from typing import Literal
from app import analysis_v2 as v2
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware
from src.inference import analyse_image, CONFIG

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000
FORMATS = {'PNG': '.png', 'JPEG': '.jpg', 'TIFF': '.tif', 'BMP': '.bmp'}
app = FastAPI(title='CopyMove Forensic AI', version='2.0.0', description='Prototype académique local. Score non probabiliste.')
app.add_middleware(TrustedHostMiddleware, allowed_hosts=['localhost', '127.0.0.1', '[::1]'])
logger = logging.getLogger(__name__)

@app.middleware('http')
async def protections(request: Request, call_next):
    # Pas de CORS ouvert, et refuser les POST provenant d'autres origines.
    origin = request.headers.get('origin')
    if request.method == 'POST' and origin and origin != str(request.base_url).rstrip('/'):
        from fastapi.responses import JSONResponse
        return JSONResponse({'detail': 'Origine non autorisée.'}, status_code=403)
    response = await call_next(request)
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'DENY'
    response.headers['Cache-Control'] = 'no-store'
    response.headers['Referrer-Policy'] = 'no-referrer'
    return response

@app.get('/', include_in_schema=False)
def interface():
    return FileResponse(ROOT / 'app' / 'index.html', media_type='text/html', headers={
        'Content-Security-Policy': "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'"})

@app.get('/api/health')
def health():
    if not CONFIG.is_file():
        raise HTTPException(503, 'Configuration SIFT absente.')
    return {'status': 'ok', 'model': 'SIFT + RANSAC', 'unet_files_present': v2.unet_available(ROOT)}


def png64(img):
    ok, encoded = cv2.imencode('.png', img)
    if not ok:
        raise RuntimeError('Encodage impossible')
    return base64.b64encode(encoded.tobytes()).decode('ascii')


def analyse_bytes(data, model="sift", details=False):
    # Valider le contenu réel, la taille et l'absence de plusieurs images/pages.
    try:
        with Image.open(io.BytesIO(data)) as img:
            fmt = img.format
            if fmt not in FORMATS:
                raise HTTPException(415, 'Format non supporté. PNG, JPEG, TIFF ou BMP uniquement.')
            if img.width * img.height > MAX_PIXELS:
                raise HTTPException(413, 'Image trop grande (16 mégapixels maximum).')
            if getattr(img, 'n_frames', 1) != 1:
                raise HTTPException(415, 'Les images animées ou multipages ne sont pas acceptées.')
            img.verify()
        # Charger complètement pour détecter les fichiers tronqués.
        with Image.open(io.BytesIO(data)) as img:
            img.load()
    except HTTPException:
        raise
    except Image.DecompressionBombError:
        raise HTTPException(413, 'Image trop grande.')
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        raise HTTPException(400, 'Image illisible ou invalide.')
    try:
        # Nom généré côté serveur, pas de chemin choisi par l'utilisateur.
        # Le fichier est supprimé même en cas d'erreur.
        with TemporaryDirectory(prefix='copymove_') as directory:
            path = Path(directory) / ('image' + FORMATS[fmt])
            path.write_bytes(data)
            original = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if original is None:
                raise HTTPException(400, 'Image non décodable par OpenCV.')
            rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
            results = []
            if model in ('sift', 'compare'):
                rapport, mask, overlay = analyse_image(path)
                results.append(v2.pack(rapport, mask, overlay, png64))
            if model in ('unet', 'compare'):
                if not v2.unet_available(ROOT):
                    raise HTTPException(503, 'Poids ou configuration U-Net absents. Utiliser SIFT ou restaurer les fichiers locaux.')
                results.append(v2.pack(*v2.analyse_unet(rgb, ROOT), png64))
            payload = {**results[0], 'original_png': png64(original), 'models': results}
            if details:
                payload['preprocessing'] = v2.previews(rgb, png64)
                if model in ('sift', 'compare'):
                    payload['explanation'] = v2.explain_sift(rgb, CONFIG, png64, results[0]['report'])
            return payload
    except HTTPException:
        raise
    except ValueError:
        raise HTTPException(400, 'Image non analysable.')
    except Exception:
        logger.exception('Échec du détecteur')
        raise HTTPException(500, 'Analyse indisponible. Vérifier la configuration locale.')

@app.post('/api/analyze', openapi_extra={'requestBody': {'required': True, 'content': {'application/octet-stream': {'schema': {'type': 'string', 'format': 'binary'}}}}})
async def analyze(request: Request, model: Literal["sift", "unet", "compare"] = "sift", details: bool = False):
    if request.headers.get('content-type', '').split(';')[0].strip().lower() != 'application/octet-stream':
        raise HTTPException(415, 'Envoyer les octets de l’image (application/octet-stream).')
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, 'Fichier trop volumineux (10 Mio maximum).')
        data.extend(chunk)
    if not data:
        raise HTTPException(400, 'Fichier vide.')
    return await run_in_threadpool(analyse_bytes, bytes(data), model, details)

@app.get('/api/metrics')
def metrics():
    path = ROOT / 'results' / 'comparison_unet_sift.csv'
    if not path.is_file():
        raise HTTPException(404, 'Résultats expérimentaux absents.')
    with path.open(encoding='utf-8-sig', newline='') as f:
        return {'rows': list(csv.DictReader(f))}

@app.get('/api/science')
def science():
    return v2.science(ROOT)

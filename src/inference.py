"""Fonction intelligente Copy-Move : une image, sans référence ni masque réel."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from src import sift_detector as sd

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'models' / 'sift_config.json'


def analyse_image(path, config_path=CONFIG):
    """Retourne un rapport JSON-compatible, un masque 0/1 et une image RGB annotée."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Image introuvable : {path}')
    if path.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}:
        raise ValueError('Format non accepté.')
    config = json.loads(Path(config_path).read_text(encoding='utf-8'))
    # Même lecture et même conversion que dans les notebooks.
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f'Image illisible : {path}')
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    debut = perf_counter()
    score, decision, mask, candidates = sd.predict(rgb, config)
    duree = (perf_counter() - debut) * 1000
    # Le masque reste indépendant du seuil de classification, comme lors de l'évaluation.
    overlay = rgb.copy()
    zone = mask > 0
    overlay[zone] = (0.55 * rgb[zone] + 0.45 * np.array([255, 0, 0])).astype(np.uint8)
    rapport = {
        'image': path.name,
        'modele': 'SIFT + RANSAC',
        'prediction': int(decision),
        'decision': 'Copy-Move suspecte' if decision else 'Copy-Move non detectee',
        'score_correspondances': int(score),
        'seuil_correspondances': int(config['image_threshold']),
        'correspondances_candidates': int(candidates),
        'surface_masque_pct': float(100 * mask.mean()),
        'dimensions': {'hauteur': int(rgb.shape[0]), 'largeur': int(rgb.shape[1])},
        'latence_detecteur_ms': round(duree, 3),
        'opencv_version': cv2.__version__,
        'opencv_validation': config.get('opencv_version'),
        'avertissement': 'Score non probabiliste. Masque indicatif, meme sous le seuil. Resultat non probant.'
    }
    return rapport, mask, overlay


def main():
    parser = argparse.ArgumentParser(description='Analyse experimentale Copy-Move')
    parser.add_argument('image', type=Path)
    parser.add_argument('--output', type=Path, required=True, help='Nouveau dossier de sortie')
    args = parser.parse_args()
    rapport, mask, overlay = analyse_image(args.image)
    args.output.mkdir(parents=True, exist_ok=False)
    if not cv2.imwrite(str(args.output / 'mask.png'), mask * 255):
        raise OSError('Echec de sauvegarde du masque')
    if not cv2.imwrite(str(args.output / 'overlay.png'), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)):
        raise OSError('Echec de sauvegarde de la superposition')
    contenu = json.dumps(rapport, indent=2, ensure_ascii=False)
    (args.output / 'report.json').write_text(contenu + '\n', encoding='utf-8')
    print(contenu)


if __name__ == '__main__':
    main()

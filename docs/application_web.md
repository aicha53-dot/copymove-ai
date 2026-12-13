# CopyMove Forensic AI — intégration applicative

Prototype académique local, pas un outil de preuve forensique. L'interface utilise SIFT + RANSAC, sélectionné après comparaison exploratoire avec U-Net. Aucun seuil ni poids n'est modifié.

## Installation Windows
Depuis la racine `copymove-ai`, avec le venv existant activé :

```powershell
python -m pip install -r requirements-app.txt
python -m pip check
python -m unittest discover -s tests -v
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Ouvrir http://127.0.0.1:8000 ; Swagger : http://127.0.0.1:8000/docs. Arrêt : Ctrl+C. Les datasets, le modèle U-Net et CUDA ne sont pas nécessaires à l'inférence SIFT ; conserver `models/sift_config.json`, `src/inference.py`, `src/sift_detector.py`. Le fichier `results/comparison_unet_sift.csv` permet l'affichage des scores. Vérifier la licence avant partage de données ou d'images. Ne pas exposer le service sur Internet.

## Architecture et API
Interface HTML/CSS/JS (présentation) → API REST FastAPI (transport HTTP/JSON) → `src/inference.py` (service applicatif) → `src/sift_detector.py` et `models/sift_config.json` (couche intelligente et configuration). Données temporaires supprimées après traitement ; résultats scientifiques lus dans le CSV local.

- `GET /` : interface web.
- `GET /api/health` : vérifie la présence de la configuration.
- `POST /api/analyze` : octets de l'image (`Content-Type: application/octet-stream`), résultat JSON, masque et images en PNG base64. 400 image invalide, 413 taille excessive, 415 format refusé, 500 erreur interne.
- `GET /api/metrics` : résultats expérimentaux sauvegardés, sans nouvel apprentissage.
- `GET /docs` : documentation interactive OpenAPI.

## Sécurité et limites
Validation du contenu réel et du format (PNG/JPEG/TIFF/BMP), 10 Mio maximum, 16 mégapixels maximum, fichiers multipages/animés refusés, noms temporaires générés, pas de chemin arbitraire ni conservation volontaire des uploads, origine des POST contrôlée, hôtes locaux uniquement, pas de CORS ouvert, protections HTTP de base. Les erreurs internes ne sont pas détaillées au client. Le décodage d'images reste une surface d'attaque ; garder les dépendances à jour. Pas d'authentification, de quotas multiutilisateurs, d'isolation forte ni de TLS : usage local uniquement. Une mise en production nécessiterait ces protections, un audit et une validation scientifique supplémentaire. Les scores ne sont pas probabilistes, et les masques ne sont pas une preuve.

## Recette manuelle restante
1. Importer une image personnelle, puis une image authentique et une falsifiée de test autorisées.
2. Vérifier que score, décision, seuil et masque correspondent au module CLI pour le même fichier.
3. Télécharger le JSON et les deux PNG ; comparer les masques.
4. Tester un fichier texte renommé en PNG, un fichier vide et un fichier trop volumineux.
5. Capturer l'interface et Swagger ; documenter les limites. Valider l'exécution Windows avant de déclarer l'application terminée.

## Traçabilité
Ce lot ajoute uniquement la couche web, l'API, des tests et ce guide. Les notebooks 01–05 et les résultats scientifiques ne sont pas modifiés. Pour la livraison, documenter le hash du modèle U-Net, les versions Python/OpenCV, les exclusions, les splits groupés et les licences dans la Data Card ; sauvegarder les poids localement. Compléter l'analyse qualitative des répétitions et préciser que la localisation externe n'a pas été mesurée.

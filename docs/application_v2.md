# CopyMove Forensic AI — V2

## Mise à jour depuis la V1
Arrêter Uvicorn (Ctrl+C). Extraire le ZIP à la racine `copymove-ai`, remplacer seulement `app/api.py` et `app/index.html`. Les trois autres fichiers sont nouveaux. Le code scientifique, les CSV, les configurations et les poids ne sont pas remplacés.

Dans PowerShell :
```powershell
cd C:\Users\aicha\copymove-ai
& "C:\Users\aicha\CopyMove-Forensic-AI\.venv\Scripts\Activate.ps1"
python -m pip install -r requirements-app.txt
python -m pip check
python -m unittest discover -s tests -v
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```
Ouvrir http://127.0.0.1:8000 et actualiser avec Ctrl+F5. Les dépendances scientifiques déjà installées dans le venv sont nécessaires à U-Net (PyTorch, pandas, scikit-learn, OpenCV, NumPy). Ne pas réentraîner. Conserver `models/unet_rgb.pth`, `models/pipeline_config.json` et `models/sift_config.json`. U-Net est chargé au premier appel, avec vérification SHA-256 et métadonnées par le pipeline d'origine. Redémarrer le serveur après toute restauration des fichiers. Le mode SIFT reste utilisable sans poids U-Net.

## Fonctionnalités
Neuf sections : vue d'ensemble, analyse, datasets, prétraitement, modèles, performances, explicabilité, erreurs, architecture. Les graphiques lisent les CSV existants. Les informations de cadrage statiques sont propres à cette expérience. Les données manquantes restent non disponibles. L'interface ne fournit aucune estimation de Dice ou IoU pour une image non annotée.

L'API REST V1 reste accessible : `POST /api/analyze` avec octets de l'image et Content-Type application/octet-stream. V2 ajoute les paramètres `model=sift|unet|compare` et `details=true`. La réponse conserve les champs historiques du premier modèle et fournit `models` (rapports et masques). `GET /api/science` fournit des agrégats issus d'une liste fermée de CSV. `GET /api/health` signale la présence des fichiers U-Net (pas leur validité, contrôlée au chargement). Swagger : `/docs`.

Les visualisations SIFT sont recalculées avec les mêmes fonctions et paramètres ; elles sont masquées si le nombre de candidats ou de correspondances retenues ne concorde pas. Les six aperçus de filtres et l'histogramme sont pédagogiques et ne changent pas l'entrée des détecteurs. Le score U-Net est la moyenne des scores du 1 % de pixels les plus suspects, pas une probabilité calibrée. Les scores SIFT et U-Net ont des unités différentes. Les masques ne sont pas des preuves. La comparaison des modèles est exploratoire. La localisation externe n'a pas été évaluée.

## Recette à effectuer sur Windows
- Vérifier 20 tests automatisés, vérifier la présence et le chargement des vrais poids.
- Analyser `001_F.png` avec SIFT : score attendu 48, surface 3,75 % dans l'environnement initial. Comparer les masques et décisions sur la même image. Analyser avec U-Net puis avec les deux.
- Vérifier les points, les lignes RANSAC, les filtres et l'histogramme. Tester une image personnelle et un fichier invalide. Télécharger JSON et PNG pour chaque modèle et vérifier Réinitialiser.
- Vérifier les résultats CSV et les graphiques, Swagger, et les 9 sections. Garder des captures locales.

## Vérification du lot livré
20 tests Python réussis dans un environnement Linux CPU, OpenCV 4.13.0, PyTorch 2.10.0 CPU. Le test de comparaison utilise un checkpoint synthétique temporaire (aucune mesure scientifique). Syntaxe JavaScript vérifiée avec Node. Le navigateur de vérification a refusé la navigation localhost (ERR_BLOCKED_BY_ADMINISTRATOR), donc le parcours web V2 n'a pas été validé ici. La validation réelle sur Windows et avec les poids d'origine reste obligatoire.

## Sécurité et déploiement
Conserver l'écoute 127.0.0.1, les contrôles de taille/format/dimensions et d'origine de la V1. Aucune donnée brute ajoutée dans ce lot. Les sorties locales et les images de dataset ne doivent pas être publiées sans autorisation. Pas de garantie de sécurité de production : authentification, HTTPS, quotas et audit nécessaires pour un service public. La vérification SHA-256 suppose une configuration locale de confiance. Le score ne permet pas une expertise forensique définitive.

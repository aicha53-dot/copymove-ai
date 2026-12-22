# CopyMove Forensic AI — audit de phase 0

Aicha EL BEKALI et Malak ACHARI · EMSI · 14 décembre 2026

**GO_CONDITIONAL pour préparer la phase 1.** Préserver la référence locale et les partitions, puis rendre l’environnement reproductible. La livraison finale reste bloquée par CASIA CMFD, les limites expérimentales et les preuves de recette manquantes. L’audit suit le sujet 13 retranscrit dans la demande. Le PDF original du professeur n’est pas dans le dépôt examiné.

## 1. État et périmètre

Branche main au même niveau que la référence locale origin/main, sans actualisation réseau. HEAD 6f6dcf0 ignore les sorties locales d’inférence. Historique antérieur, du plus ancien au plus récent, fb8f018 initialisation, 9287621 EDA et U-Net, 60c32db comparaison SIFT, 381d4a3 inférence, a0bf469 application V1. Les résultats ci-dessous concernent le répertoire de travail.

Avant livraison des documents, app/api.py et app/index.html modifiés, app/analysis_v2.py, tests/test_v2.py et docs/application_v2.md non suivis. À la reprise, notebooks/05_SIFT_RANSAC.ipynb présente aussi un changement de nom du noyau Jupyter. Aucun de ces écarts n’a été corrigé. Un clone de HEAD seul ne reproduit ni la V2 ni les poids locaux.

## 2. Structure et documentation

| Emplacement | Constat |
|---|---|
| README.md et requirements*.txt | Objectif et auteurs présents. CASIA encore optionnel. Cinq fichiers de dépendances, pas de guide global de restauration. |
| docs/ | analyse_besoin.md couvre A à H. etude_datasets.pdf, six pages de cadrage, besoins, candidats, choix, architecture et références. architecture.md propose une conception. application_web.md et application_v2.md décrivent deux états. Aucun rapport expérimental final ni jeu de captures de recette identifié. |
| data/raw et data/processed | Ignorés par Git. audited_images.csv, manifest.csv et preprocessing.json locaux. Acquisition manuelle documentée en partie dans 01_EDA, sans script autonome d’acquisition ni trois Data Cards complètes. |
| notebooks/ | 01_EDA, 02_Preprocessing, 03_Training, 04_Evaluation, 05_SIFT_RANSAC avec sorties enregistrées. Lecture statique, aucune réexécution d’apprentissage. EDA sur luminosité, contraste, entropie, netteté, contours, texture, surfaces et dégradations. |
| src/ et models/ | pipeline.py, sift_detector.py, inference.py. Deux configurations JSON suivies et un checkpoint local unet_rgb.pth ignoré. |
| results/ | 21 CSV suivis, dont inventaire, historique, validations, prédictions, erreurs et comparaison. Six sorties locales sous inference/ pour deux exemples. Aucun suivi MLflow ou DVC identifié. |
| app/ et tests/ | FastAPI, adaptateur V2, interface HTML/JS, suites API, inférence et V2. Pas de Dockerfile, Compose ou workflow CI de livraison identifié. |

## 3. Données et indépendance

Comptage récursif des fichiers sous chaque dossier brut, sans compter à nouveau le contenu des archives.

| Corpus | Fichiers locaux | Usage |
|---|---|---|
| CoMoFoD Small | 10 403 dont 6 800 PNG, 3 600 JPG, 2 TXT et 1 RAR. 5 000 O, 5 000 F, 200 B, 200 M | 200 groupes bruts avec 25 versions par classe. 199 groupes actifs. |
| COVERAGE | 505 dont 200 images TIFF, 300 masques TIFF, 4 MAT et 1 TXT | 100 couples bruts, 91 couples externes actifs. Le readme local réserve les données à la recherche non commerciale avec citation. |
| casia_cmfd | 5 123 PNG sous CASIA2.0_Groundtruth uniquement | Zéro ligne dans le manifeste. Ni images d’entrée appariées ni preuve d’absence de splicing. Voir le [plan CASIA](CASIA_INTEGRATION_PLAN.md). |

| Partition | Groupes | Scènes regroupées | Authentiques | Falsifiées | Usage effectif prévu par le code |
|---|---:|---:|---:|---:|---|
| Train | 157 | 28 | 3 925 | 3 925 | 2 198 lignes pour 7 versions par classe |
| Validation | 18 | 6 | 450 | 450 | 36 images BASE |
| Test interne | 24 | 7 | 600 | 600 | 48 BASE et 1 152 variantes séparées |
| Externe | 91 | 91 | 91 | 91 | Classification seulement |
| Exclus | 10 | 10 | 34 | 0 | Originaux sans partenaire utilisable |

Les 10 200 images candidates donnent 34 rejets dans results/invalid_images.csv puis 10 166 lignes de manifeste dont 34 exclues, soit 10 132 actives. Les 25 falsifications C099 échouent au contrôle du masque B coloré. Pour COVERAGE, comparaison directe des dimensions de chaque image falsifiée avec copy, forged et paste. Les neuf écarts concernent 41, 48, 55, 56, 57, 58, 59, 61 et 95. Par exemple, image 41 de 588 × 376 pour des masques de 715 × 376. Ne pas supposer qu’un simple redimensionnement suffit. L’exclusion des couples externes incomplets se fait dans le notebook 02 après group_and_split. Appeler la fonction seule ne reproduit pas ce filtrage.

**Contrôles directs.** Relecture des dimensions et SHA-256 des 10 166 images du manifeste, comparaison aux dimensions des masques référencés. Aucun écart. Empreintes du RAR, du manifeste et du checkpoint conformes aux enregistrements, valeurs dans le [JSON](../../results/audit/phase00_audit.json). Les dimensions ne garantissent pas l’alignement sémantique. CoMoFoD utilise B binaire, M sert au contrôle visuel. Authentiques à masque nul. COVERAGE utilise une union candidate copy (source) OU forged (cible). paste désigne la région similaire recouverte. La convention externe reste à valider, d’où l’absence de Dice et IoU externes dans 04 et 05.

**Fuites.** Zéro intersection entre partitions actives pour groupe, scène, chemin, SHA-256, pixel_hash et dHash enregistrés. Aucun couple d’originaux BASE inter-partitions à distance de Hamming ≤ 5 sur les dHash du manifeste. Les pixels identiques et voisins dHash sont regroupés transitivement avant séparation à graine 42. Des composantes atteignent 13 groupes. Revoir les liens dans results/duplicate_links.csv. Sept scènes regroupées en test limitent la précision des estimations. Les variantes ne sont pas indépendantes. Les empreintes perceptuelles n’excluent pas tous les recadrages.

COVERAGE intervient dans le contrôle des formats et des doublons. Aucune ligne externe dans les sélections d’entraînement ou de validation observées. Les seuils viennent de la validation CoMoFoD dans 03 et 05. L’historique des décisions manuelles ne peut être certifié. Les résultats externes ont déjà été consultés, donc conserver un protocole figé et signaler cette exposition.

## 4. Méthodes et résultats

U-Net RGB à convolutions doubles, normalisation de lot, ReLU, trois descentes 16/32/64, fond 128, remontées transposées et sortie binaire. Le chargeur et predict_map partagent preprocess, RGB normalisé par 255, proportions préservées, padding à 256, interpolation au plus proche pour la cible. Le padding est ignoré dans la perte BCE et Dice. Restauration à la taille d’origine. Un retournement horizontal aléatoire conjoint est activé uniquement en train. BASE, JC5, NA2, IB2, BC2, CR2 et CA2 en train. Aucun groupe perdu déclaré dans preprocessing.json.

Adam à 0,0001, lot 4, maximum 25 époques, patience 5. Historique de 16 époques, poids retenus à 11. Score moyen du centile supérieur de la carte, seuil image 0,385366 et pixel 0,4. F1 validation 0,7234 et Dice 0,2399. Chargement avec vérification SHA-256 et cohérence des métadonnées. Le chargeur compare le hash enregistré dans le checkpoint à la configuration. Le fichier manifeste a été contrôlé séparément durant cet audit.

SIFT recherche des correspondances dans l’image en gris, côté maximal 512, 1 800 points demandés, distance minimale 18, ratio 0,90. RANSAC affine filtre géométriquement à 3 pixels, seuil de décision 8. F1 validation 0,7083 et Dice 0,2612. La géométrie fournit des indices visibles, avec peu de points en zones lisses. Aucun détecteur ORB autonome identifié.

Mesures historiques de results/comparison_unet_sift.csv, arrondies. Les prédictions CSV ont été relues sans réévaluer les réseaux. Les latences historiques ne mesurent pas le service actuel.

| Méthode et lot | n | Exactitude | Précision | Rappel | F1 | AUC | Dice | IoU | Médiane ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| U-Net interne |48|0,563|0,800|0,167|0,276|0,549|0,059|0,032|6,27|
| SIFT interne |48|0,500|0,500|0,625|0,556|0,571|0,192|0,144|83,76|
| U-Net variantes |1152|0,532|0,585|0,220|0,320|0,553|0,056|0,030|6,89|
| SIFT variantes |1152|0,505|0,505|0,582|0,540|0,550|0,183|0,136|85,90|
| U-Net externe |182|0,505|0,504|0,725|0,595|0,495|—|—|6,67|
| SIFT externe |182|0,571|0,543|0,901|0,678|0,696|—|—|46,29|

La référence toujours négative de final_metrics.csv obtient 0,50 d’exactitude et F1 nul en interne. Le F1 externe U-Net masque une AUC proche du hasard et 65 fausses alertes sur 91 originaux. SIFT en produit 69. La généralisation reste fragile.

## 5. Erreurs et conformité Computer Vision

Dans results/error_analysis.csv et sift_error_analysis.csv, U-Net donne 23 VN, 1 FP, 20 FN et 4 VP dont 4 localisations imprécises. SIFT donne 9 VN, 15 FP, 9 FN et 15 VP dont 12 localisations imprécises. Une bonne décision image ne garantit donc pas un masque exploitable.

Analyse descriptive des 24 positifs internes, sans modification de seuil. Pour les six plus petites unions (mask_ratio ≤ 1,679 %), U-Net détecte 0/6 et SIFT 6/6, IoU moyennes respectives 0,004 et 0,043. Pour les six textures globales les plus faibles, chacun détecte 1/6, IoU 0,064 et 0,000. Ces sous-groupes peuvent se chevaucher. La texture globale ne décrit pas nécessairement la région copiée et la surface ne mesure pas la taille sémantique d’un objet. Il manque des annotations locales et une étude dédiée des répétitions sémantiquement ambiguës. Les correspondances SIFT et les superpositions aident à interpréter les sorties. La carte de segmentation U-Net ne démontre pas une attribution causale.

**Conformité partielle.** Classification, localisation interne, prétraitement, apprentissage et essai externe documentés. CASIA, analyse qualitative, validation des conventions et robustesse restent à compléter.

## 6. Application, environnement et tests

Python 3.13.13, FastAPI 0.168.0, Uvicorn 0.47.0, OpenCV 4.13.0.92, NumPy 2.4.4, pandas 2.3.3. RTX 3070 Laptop visible via nvidia-smi, pilote 610.47. PyTorch 2.11.0+cpu, torch.version.cuda nul et CUDA indisponible dans ce processus. Torchvision 0.26.0. Les profils demandent Torch 2.9.1 et torchvision 0.24.1 CPU ou cu128. OpenCV diffère de la configuration SIFT 5.1.0. scikit-image absent. Pillow 12.2.0 installé, requirements.txt impose 13.0.0 alors que requirements-app.txt impose <13. pip check ne trouve aucune dépendance installée cassée, ce qui ne résout pas les contraintes contradictoires. Versions détaillées dans le JSON.

Commandes contrôlées depuis la racine Windows

    python -B -m unittest discover -s tests -v
    python -m uvicorn app.api:app --host 127.0.0.1 --port 8000

Première exécution sous restrictions TEMP, 3 échecs et 7 erreurs. Relance inchangée avec accès Windows, **20/20 en 17,643 s**, 10 API, 4 inférence, 6 V2. Avertissement de dépréciation Starlette/httpx. Les tests V2 utilisent notamment des poids synthétiques.

Contrôle distinct avec Uvicorn programmatique sur 127.0.0.1, port libre attribué par le système, serveur arrêté ensuite. Le port 8000 documentaire n’a pas été testé spécifiquement. HTTP 200 sur GET /, /api/health, /api/metrics, /api/science et POST /api/analyze?model=compare&details=true avec un seul PNG brut par requête. SIFT par défaut, options unet et compare. Les vrais poids ont produit sur 001_F puis 001_O des scores U-Net de 0,99154 et 0,97018. Scores SIFT 48 et 30. Les deux détecteurs signalent les deux images, donc faux positif commun sur l’original. C001 appartient au train. Ce test vérifie le fonctionnement seul.

Interface servie, code de téléchargement PNG et rendu des modèles inspecté, parcours navigateur non exécuté. Validation du contenu, hôtes locaux, vérification Origin si présent, limites 10 Mio et 16 millions de pixels, fichiers temporaires, verrou U-Net et rejet des poids invalides. La santé signale la présence des fichiers sans garantir leur chargement. Charge simultanée, mémoire, exposition distante et installation vierge non validées. Conserver le périmètre local.

**Conformité applicative partielle.** Voir les 12 étapes et les livrables dans la [matrice](REQUIREMENTS_TRACEABILITY.md). La [feuille de route](FINALIZATION_ROADMAP.md) détaille les conditions de reprise. Aucune modification des données, du code, des splits ou des modèles, aucun entraînement, commit ou push. Fin de phase 0.

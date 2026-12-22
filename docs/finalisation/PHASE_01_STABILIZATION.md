# Phase 1 · Reproductibilité et stabilisation

CopyMove Forensic AI · Aicha et Malak · 14 décembre 2026

**GO technique.** Les deux environnements isolés Windows fonctionnent avec l’application V2 et les artefacts historiques. Aucune nouvelle expérience scientifique. Phase 2 non commencée.

## Protection avant intervention

main, HEAD 6f6dcf0, même référence locale origin/main. Les cinq documents de phase 0, les différences Git, les fichiers non suivis et les exclusions ont été contrôlés. La sauvegarde privée .venv-backup-phase1/20261214-061350/ contient les fichiers suivis dans leur état de travail, les éléments non suivis utiles, les documents de phase 0, le checkpoint, les métadonnées traitées, diff.patch, packages.json, before.json et hashes.json. Copies vérifiées par SHA-256. Le dossier est ignoré par la règle .venv-*/ et ne doit pas être traité comme un environnement jetable. Les données brutes sont inventoriées par empreinte, sans deuxième copie. Aucune collecte de secrets.

Les fichiers préexistants app/api.py, app/index.html, notebooks/05_SIFT_RANSAC.ipynb (nom de noyau), app/analysis_v2.py, docs/application_v2.md et tests/test_v2.py sont préservés octet pour octet. Les trois derniers étaient non suivis. Les configurations, le checkpoint, le manifeste qui contient les splits, les 21 CSV et les données sont protégés par le même contrôle. Deux comparaisons dont une après l’essai navigateur ont confirmé 16 082 fichiers identiques, zéro absence et zéro ajout dans les dossiers de données, poids et exemples historiques. Voir [intégrité](../../results/environment/integrity_check.json). Les empreintes individuelles des corpus restent privées. Les empreintes de groupe agrègent les lignes triées par chemin, sous la forme empreinte, deux espaces, chemin relatif puis LF.

## Diagnostic et corrections

Windows 11 build 26300, Python 3.13.13 x64 global sans venv actif au diagnostic. L’interpréteur global sous AppData/Local/Programs/Python/Python313 est resté intact. Le venv d’un autre projet mentionné dans docs/application_v2.md possédait déjà torch 2.9.1+cu128, torchvision 0.24.1+cu128, CUDA disponible et pip check propre. Il n’a pas servi d’environnement d’installation.

| Composant | Global avant | Profils isolés après | Motif |
|---|---|---|---|
| Pillow | 12.2.0 | 12.3.0 | Seul pin direct corrigé dans requirements.txt, auparavant 13.0.0. Compatible avec requirements-app.txt ≥10 et <13 et Streamlit 1.56.0 global ≥7.1 et <13. Streamlit inutile à FastAPI. |
| Torch / torchvision | 2.11.0+cpu / 0.26.0+cpu | 2.9.1 / 0.24.1 avec suffixe +cpu ou +cu128 | Reprise des deux couples déjà fixés par le projet et publiés par [PyTorch](https://pytorch.org/get-started/previous-versions/#v291). |
| NumPy / pandas | 2.4.4 / 2.3.3 | 2.5.4 / 3.1.1 | Pins scientifiques existants. |
| SciPy / scikit-learn / scikit-image | 1.17.1 / 1.6.1 / absent | 1.18.1 / 1.9.1 / 0.26.0 | Restauration du profil scientifique déclaré. |
| OpenCV | 4.13.0.92 | 5.1.0.95 | Version déclarée, cohérente avec SIFT historique. |
| Matplotlib / seaborn | 3.10.8 / 0.13.2 | 3.11.2 / 0.13.2 | Visualisation des notebooks selon les pins. |
| tqdm / PyYAML | 4.67.3 / 6.0.3 | 4.70.1 / 6.0.4 | Dépendances déclarées conservées. |
| ipykernel / JupyterLab / notebook | 7.2.0 / 4.6.4 / 7.6.3 | 7.4.0 / 4.6.6 / 7.6.5 | Profil de développement existant. |
| FastAPI / Uvicorn / httpx | 0.168.0 / 0.47.0 / 0.28.1 | 0.168.0 / 0.56.0 / 0.29.0 | Versions résolues dans les bornes existantes, puis gelées pour le serveur et les tests. |
| pip | 26.3 | 26.0.1 | Version embarquée avec les venv, sans mise à jour globale. |

pip check était propre sur le Python global car Pillow 13 n’y était pas installé. Le conflit concernait les fichiers de spécification. Aucune dépendance cassée sur les deux installations neuves. Les scripts de setup ont ensuite été rejoués avec les gels mesurés comme contraintes. Les 129 lignes de chaque pip freeze sont restées identiques. Les deux configurations PyTorch et le profil application ont donc pu conserver leurs spécifications. [Avant](../../results/environment/phase01_before.json) et [après](../../results/environment/phase01_after.json) détaillent versions, chemins et imports. Aucun changement de pilote ou de Toolkit.

## Validation de calcul et de V2

nvidia-smi indique RTX 3070 Laptop, 8 192 Mio, pilote 610.47, CUDA UMD 13.3. nvcc absent du PATH, sans conclusion sur une éventuelle installation hors PATH. Le profil CPU renvoie torch.version.cuda nul. Le profil GPU expose CUDA 12.8 et is_available vrai. Tensor CUDA 4 × 4, somme du produit avec sa transposée 3 680 vérifiée contre le CPU. Convolution de sortie 1 × 2 × 2 × 2, perte 56,3624, gradients finis non nuls et synchronisation réussie. Aucun pas d’optimisation. Pic des allocations PyTorch de 8 526 336 octets pour la sonde, 39 504 384 avec l’inférence, hors mémoire du contexte et des autres processus.

Le vrai checkpoint est chargé sur CPU et GPU en mode évaluation. Le contrôle FP32 désactive TF32 pour limiter les écarts de calcul. L’ordre des additions peut varier entre noyaux. On tolère 10⁻⁴ en erreur absolue maximale par pixel et 10⁻⁵ pour le score agrégé, moins sensible aux variations locales. Ces bornes de non-régression sont techniques, distinctes des seuils du détecteur. Décision identique exigée, pixels de masque divergents comptés. Sur 001_F et 001_O, maximum respectif 1,878 × 10⁻⁶ et 1,490 × 10⁻⁶, aucune différence de score ou de masque. Ces deux exemples du train ne prouvent pas une équivalence générale. Le faux positif historique sur 001_O persiste pour les deux méthodes. [Mesures GPU](../../results/environment/gpu_validation.json).

Chaque profil a réussi les 20 tests historiques et les deux tests de parité (arrondis acceptables et rejets de dérives). Les quatre GET /, /api/health, /api/metrics, /api/science et les POST /api/analyze en comparaison détaillée répondent 200 avec un PNG par appel. Dans Brave, le serveur GPU local sur le port 18763 a affiché le tableau de bord, puis la comparaison de 001_F.png, 48 correspondances SIFT, surface 3,75 %, U-Net 0,9915 sur cuda et surface 2,24 %. Onglet et serveur de test fermés. Les téléchargements JSON et PNG n’ont pas été exercés. Avertissement Starlette sur httpx dans TestClient et favicon.ico absent (404), sans échec des routes requises. Aucun test de charge ni de déploiement distant.

Les [résultats de validation](../../results/audit/phase01_validation.json) incluent les recalculs des six CSV de prédictions, vérifiés sous les deux profils. Voir [protocole historique](HISTORICAL_BASELINE.md) et [guide pratique](REPRODUCIBILITY_GUIDE.md).

## Références académiques locales

Les noms avec suffixes (5) ou (4) n’ont pas été trouvés. Versions sans suffixe consultées dans le dossier local suivant, sans copie dans Git.

    %USERPROFILE%\OneDrive - Ecole Marocaine des Sciences de l'Ingénieur\Bureau\5annee\computer vision\projet\

- Projets CV.pdf, page 7, sujet 13. Détection et localisation, justification, apprentissage, métriques et analyse différenciée des erreurs, prétraitement obligatoire, XAI recommandée. SHA-256 4101d2e88b28a8335b8dd0a2a14c319121cb4fdbe06408020fa11bd50d980e1f.
- Cahier de charge dev app inte.pdf, page 1 pour les 12 étapes, pages 2 et 3 pour les livrables. SHA-256 a198029ce94ca743d83c9e8c2e1599818780bf0b957f6f8fd098dcc1cf57ff6d.
- CopyMove_Etude_datasets_Aicha_Malak.pdf, identique à docs/etude_datasets.pdf déjà suivi. SHA-256 6b6dff41d0ab109d9813d00075774fbe7521a2a7ea20434dfcea71c400d90c4b. Le caractère conditionnel de CASIA dans ce cadrage ancien est dépassé par l’objectif final du binôme.

La [matrice](REQUIREMENTS_TRACEABILITY.md) compte 31 VALIDÉ, 26 PARTIEL, 3 MANQUANT et 1 NON VÉRIFIABLE. La conformité scientifique complète reste ouverte.

## Préparation Git sans commit

1. Regrouper les composants applicatifs V2 avec leurs tests et leur guide. Examiner séparément le simple renommage du noyau du notebook 05 pour éviter une dépendance locale.
2. Regrouper requirements.txt, les scripts, tests/test_environment.py, les deux gels et .gitignore. Conserver les autres requirements existants.
3. Regrouper README, audits, matrice, feuille de route et preuves de validation après revue des chemins personnels dans les JSON. Éviter la publication de chemins absolus personnels.
4. Garder hors Git la sauvegarde, les environnements, les secrets, les données, les poids, les sorties temporaires, les supports enseignants et les caches. docs/references/ est désormais ignoré. Aucun ajout à l’index, commit ou push effectué.

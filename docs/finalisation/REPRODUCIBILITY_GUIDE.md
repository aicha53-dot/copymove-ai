# Reproduire CopyMove Forensic AI V2 sous Windows

## 1. Préparer les fichiers

Utiliser Python 3.13 x64, PowerShell et un terminal ouvert à la racine. Vérifier la présence de app/analysis_v2.py, app/api.py et app/index.html dans leur version V2. HEAD 6f6dcf0 seul ne contient pas ces évolutions locales. Conserver ensemble les CSV historiques, models/pipeline_config.json et models/sift_config.json.

Les artefacts hors Git doivent provenir de la sauvegarde autorisée du projet. Restaurer models/unet_rgb.pth et, pour la vérification complète, data/processed/manifest.csv, preprocessing.json dans ce même dossier et data/raw/comofod/CoMoFoD_small_v2/001_F.png et 001_O.png. Pour reproduire les analyses de données, restaurer l’ensemble de data/raw et data/processed avec leurs chemins originaux. Ne jamais remplacer des fichiers différents sans conserver les deux versions. Comparer les SHA-256 à results/environment/integrity_check.json. Le chargement du réseau contrôle son empreinte. Les poids ne sont pas publiés via Git. Sans poids, utiliser uniquement SIFT et attendre un échec du contrôle complet.

## 2. Installer un seul profil par environnement

```powershell
python --version
.\scripts\setup_cpu.ps1
.\scripts\run_tests.ps1 -ProfileName cpu
.\.venv-cpu\Scripts\python.exe -B scripts/check_baseline.py
```

Pour le poste NVIDIA, utiliser les commandes suivantes à la place.

```powershell
nvidia-smi
.\scripts\setup_gpu.ps1
.\scripts\run_tests.ps1 -ProfileName gpu
.\.venv-gpu\Scripts\python.exe -B scripts/check_baseline.py
```

Le paramètre -Python des scripts setup accepte le chemin d’un interpréteur 3.13 si plusieurs Python sont présents. Les scripts créent ou réutilisent .venv-cpu et .venv-gpu. Dans VS Code, sélectionner directement le python.exe sous Scripts du profil voulu, y compris pour le noyau des notebooks. Éviter une activation implicite d’un autre projet.

requirements.txt fixe le socle scientifique, requirements-app.txt les bornes de l’API et requirements-dev.txt Jupyter. Les fichiers CPU et GPU sélectionnent les distributions PyTorch officielles, sur des index distincts de PyPI. Ne pas installer les deux profils dans le même environnement. Les scripts utilisent les pip-freeze sous results/environment comme contraintes. Ces fichiers doivent accompagner les scripts et enregistrent les versions observées. Pour contrôler une réinstallation, comparer les lignes du gel avec la sortie de python -m pip freeze du profil. Les fichiers de gel ne configurent pas eux-mêmes les index PyTorch.

La [page d’installation PyTorch](https://pytorch.org/get-started/locally/) donne les prérequis. Le [tableau officiel des versions](https://pytorch.org/get-started/previous-versions/#v291) associe Torch 2.9.1 à torchvision 0.24.1 sur Windows en CPU et cu128. Conserver le pilote existant. La version CUDA indiquée par nvidia-smi décrit le pilote. torch.version.cuda identifie la distribution PyTorch. nvcc concerne le Toolkit de compilation, inutile pour ces roues précompilées.

## 3. Valider et démarrer

run_tests.ps1 exécute unittest puis scripts/verify_environment.py. Le second contrôle importe les bibliothèques, exige pip check propre, charge le checkpoint et appelle V2 sur deux PNG sans masque. Le profil GPU impose CUDA, contrôle produit matriciel et gradients d’une convolution isolée, puis compare le réseau historique en inférence CPU et GPU. Aucun optimiseur ni sauvegarde des poids. Les échecs TEMP nécessitent un répertoire temporaire Windows accessible en lecture et écriture. Ne pas désactiver de tests.

```powershell
.\.venv-gpu\Scripts\python.exe -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Remplacer gpu par cpu selon le profil. Ouvrir http://127.0.0.1:8000, choisir Analyse intelligente, importer un PNG et comparer les modèles. Contrôler décision, score, masque et avertissement. Arrêter avec Ctrl+C. Ne pas exposer ce serveur de démonstration sur le réseau.

## 4. Contrôler la conservation

Depuis le poste d’origine, la commande ci-dessous compare tous les fichiers de l’inventaire privé initial. Sur un autre poste, obtenir ce fichier par transfert privé autorisé et adapter le chemin.

```powershell
python -B scripts/check_integrity.py .venv-backup-phase1/20261214-061350/hashes.json
```

Toute divergence doit être examinée avant de poursuivre. Le script renvoie un code non nul en cas de fichiers modifiés, manquants ou ajoutés dans les répertoires de données, modèles et exemples historiques. Conserver le dossier de sauvegarde privé, distinct des deux environnements exécutables. Il ne contient pas de copie complète des corpus bruts.

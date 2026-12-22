# CopyMove Forensic AI

Aicha EL BEKALI et Malak ACHARI · EMSI 2026/2027 · Projet 13
Computer Vision et Développement d’applications intelligentes

À partir d’une seule image, l’application recherche une duplication intra-image et affiche une décision, un masque et une superposition. Les scores sont des indices. Ils ne certifient pas l’authenticité.

## Démarrage Windows

Python 3.13 x64, PowerShell depuis la racine. Choisir un profil. Pour le GPU, remplacer cpu par gpu dans les trois commandes.

```powershell
.\scripts\setup_cpu.ps1
.\scripts\run_tests.ps1 -ProfileName cpu
.\.venv-cpu\Scripts\python.exe -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Ouvrir http://127.0.0.1:8000. Le contrôle complet suppose les poids historiques et les deux images locales de référence. Voir le [guide de restauration et de validation](docs/finalisation/REPRODUCIBILITY_GUIDE.md) avant de lancer les tests sur un clone neuf. Les anciennes consignes d’activation d’un environnement dans un autre dépôt sont remplacées par ce guide.

## Organisation

| Chemin | Rôle |
|---|---|
| app/ | Interface HTML, FastAPI V2, adaptateurs SIFT et U-Net |
| src/ | Préparation, U-Net, détecteur SIFT + RANSAC et inférence |
| notebooks/ | 01 EDA, 02 prétraitement, 03 apprentissage, 04 évaluation, 05 comparaison SIFT |
| data/raw et data/processed | Corpus et manifeste locaux hors Git |
| models/ | Configurations suivies et poids locaux hors Git |
| results/ | Prédictions et métriques historiques, audits et environnements |
| scripts/ et tests/ | Installation, vérification des profils et non-régression |
| docs/ | Cadrage, architecture, documentation et [feuille de route](docs/finalisation/FINALIZATION_ROADMAP.md) |

## Protocole

CoMoFoD Small reste le corpus principal. COVERAGE est réservé au test externe. Les deux tests historiques ont déjà été consultés. [Dénominateurs et résultats](docs/finalisation/HISTORICAL_BASELINE.md). Les images et annotations CASIA CMFD sont intégrées au manifeste B, sans nouvel entraînement. Voir le [bilan de phase 2](docs/finalisation/PHASE_02_DATA_INTEGRATION.md). Le notebook 06_EDA_V2 et les tests de données nécessitent les [artefacts locaux V2](docs/finalisation/DATA_ACQUISITION_GUIDE.md). Les rapports affichés dans l’application restent historiques.

Le parcours suit le cadrage, l’acquisition, l’exploration, le prétraitement, l’apprentissage, l’évaluation des erreurs puis l’intégration. Pour une simple validation, ne pas relancer les notebooks qui écrivent les partitions, les résultats ou les poids.

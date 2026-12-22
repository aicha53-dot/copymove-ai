# CopyMove Forensic AI · EMSI · Projet 13

Aicha EL BEKALI et Malak ACHARI · Computer Vision et Déploiement d’applications intelligentes

## Préparation locale

Utiliser le poste de recette avec les données et poids locaux. Un clone Git seul ne contient pas les images ni les checkpoints. Dans le profil GPU déjà préparé, les compléments sont installés. Pour les réinstaller, utiliser `.\.venv-gpu\Scripts\python.exe -m pip install -r requirements-demo.txt`.

Dans un premier terminal PowerShell

```powershell
Set-Location C:\Users\aicha\copymove-ai
.\.venv-gpu\Scripts\python.exe -m uvicorn app.demo_api:app --host 127.0.0.1 --port 8014
```

Dans un deuxième terminal

```powershell
Set-Location C:\Users\aicha\copymove-ai
.\.venv-gpu\Scripts\python.exe -m streamlit run app/dashboard.py --server.port 8513
```

Ouvrir [Streamlit](http://127.0.0.1:8513). Vérifier [les trois détecteurs](http://127.0.0.1:8014/api/demo) avant la présentation. Ce contrôle charge les poids. Garder les deux terminaux ouverts. Ctrl+C arrête chaque serveur.

## Déroulé de quatre minutes

| Temps | Manipulation et message |
|---|---|
| 0 à 35 s | Accueil. Montrer la paire 002. L’annotation blanche couvre la source et la copie. Le détecteur reçoit seulement la photo à examiner. |
| 35 à 75 s | Analyse forensic. Lancer SIFT sur 002_O puis 002_F. Montrer les 14 paires dans le JSON, le masque et la superposition. La décision positive coexiste avec un Dice de seulement 0,141. |
| 75 à 120 s | Comparaison sur 002_F. M2 déclenche une alerte, M4 manque la copie. Les deux masques ont un Dice nul. Distinguer décision globale, localisation et temps du détecteur. |
| 120 à 155 s | Laboratoire sur 002_F. Expliquer les points SIFT et les paires compatibles avec une même transformation. Les filtres illustratifs sont séparés. |
| 155 à 195 s | Analyse SIFT sur 058_F, rotation manquée, puis 025_O, authentique avec 26 paires et fausse alerte. En réserve, 094_F illustre un changement d’échelle manqué. |
| 195 à 240 s | Résultats et architecture. Montrer les plis, une scène et la perte de validation. SIFT arrive en tête mais dépasse le plafond de fausses alertes. Conclure sur le rôle de FastAPI, des poids figés et de Streamlit. |

Les exemples sont choisis pour expliquer des comportements connus. Ils ne constituent pas une nouvelle évaluation. Les captures locales contiennent des images du corpus et sont exclues du suivi Git.

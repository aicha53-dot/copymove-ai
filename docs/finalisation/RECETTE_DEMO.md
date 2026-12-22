# Recette locale du 20 décembre 2026

**GO pour une démonstration académique sur ce poste. NO GO pour une validation forensic opérationnelle ou une certification complète de l’historique.**

## Périmètre et conservation

La dernière référence Git identifiable est 6f6dcf0, après a0bf469 pour FastAPI et 381d4a3 pour l’inférence. Elle précède les travaux locaux V2 à V5. Pour les résultats, la référence est la première série V5 scellée. Revenir à HEAD ne restituerait pas cette série.

Aucune modification expérimentale annulée. Le diff suivi initial concerne .gitignore, README.md, app/api.py, app/index.html et requirements.txt. Il contient notamment les protections de données locales, les consignes de lancement, l’évolution de l’interface et la compatibilité Pillow. Aucun retour en arrière isolé n’a été justifié. Conservation des contributions locales, des API et interfaces historiques, des scripts, configurations, notebooks, validations négatives et artefacts pour la traçabilité. Aucun entraînement, changement de seuil, de poids, de données ou de partition. Aucun commit ni push.

Ajouts de la recette

- app/demo_api.py étend l’application finale par GET et POST /api/demo. La validation et SIFT sont mutualisés avec l’API existante. Le service dépend de la configuration SIFT même pour une requête neuronale. Les poids du pli 1 sont chargés en mémoire au premier contrôle. Les durées excluent transport, rendu et chargement des poids.
- app/dashboard.py, .streamlit/config.toml et requirements-demo.txt fournissent les six vues et leurs compléments logiciels. Streamlit 1.68.0 installé dans .venv-gpu. Playwright installé séparément dans un dossier temporaire pour la recette.
- scripts/recette_demo.py contrôle le service et les vues. scripts/captures_demo.py automatise Edge. GUIDE_DEMO.md, RECETTE_DEMO.md et captures_demo/ contiennent le scénario, le présent bilan et les six captures locales avec leur règle .gitignore.

## Concordance scientifique

TRAINING_V5_REPORT.md et MODEL_COMPARISON_V5.md concordent avec les conclusions des CSV. Les moyennes des 19 scènes et les trois agrégations par pli ont été recalculées pour sept métriques à partir de scenes.csv. Les temps par scène et les médianes par image ne sont pas interchangeables.

| Méthode | Exactitude équilibrée | FPR | Dice | IoU |
|---|---:|---:|---:|---:|
| SIFT + RANSAC | 74,73 % | 38,77 % | 0,339 | 0,242 |
| M2 | 46,80 % | 85,30 % | 0,079 | 0,048 |
| M4 | 52,75 % | 70,08 % | 0,074 | 0,042 |

SIFT domine sur cette série mais dépasse 25 % de fausses alertes. L’exposition antérieure de 32 images à la validation SIFT et le petit nombre de scènes limitent la portée des conclusions. Aucun des six calibrages neuronaux n’est admissible. Le choix du pli 1 fixe une démonstration commune sur ses exemples externes. Il ne désigne aucun gagnant parmi les plis.

## Contrôles exécutés

Depuis la racine, avec les deux serveurs du [guide](GUIDE_DEMO.md) pour la seconde commande

```powershell
.\.venv-gpu\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv-gpu\Scripts\python.exe scripts/recette_demo.py
```

- Suite historique sous sandbox Windows, 14 échecs et 9 erreurs, avec refus d’accès aux dossiers temporaires. Hors sandbox, 64 tests réussis sur 65 en 7,452 s. Aucun test désactivé. Sur les 51 fichiers du contrôle historique, seul notebooks/05_SIFT_RANSAC.ipynb diffère. Son SHA-256 commence par 425a57bd, identique au contenu Git HEAD. Le verrou results/environment/integrity_check.json attend a778d3c3. Comparer à l’archive d’origine avant toute restauration ou révision du verrou.
- 44 empreintes V5 conformes, y compris les six checkpoints. L’essai initial avec les réglages PyTorch par défaut donnait deux pixels supplémentaires sur M2 pour 002_O. Après reprise des réglages V5, dont TF32 désactivé et channels_last, les 15 décisions et comptes de pixels prédits et vrais positifs correspondent aux archives. Ce contrôle ne démontre pas l’identité spatiale de tous les pixels ni la reproduction intégrale des 918 prédictions.
- OpenCV CPU et réseaux CUDA sur cinq exemples. Essai supplémentaire des deux réseaux forcés sur CPU dans le profil GPU sur 002_F, décisions M2 positive et M4 négative. Le profil .venv-cpu séparé n’a pas été certifié.
- Serveurs locaux, disponibilité des trois méthodes, rejet HTTP 400 de données invalides, fidélité RGB, dimensions, navigation des six vues, laboratoire, comparaison et graphiques vérifiés par script. Edge a importé 002_F et téléchargé deux PNG et un JSON avec 14 correspondances. Les contrôles de téléchargement portent sur les signatures PNG et le contenu JSON. La panne matérielle GPU et la disparition physique des checkpoints V5 n’ont pas été provoquées.

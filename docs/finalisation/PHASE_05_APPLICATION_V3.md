# Phase 5 — Application V3, recette locale à effectuer

Ce complément ajoute quatre fichiers, sans remplacer la V2, les données, les seuils ou les checkpoints. La nouvelle interface est `/v3`, le point d’entrée Uvicorn `app.api_v3:app`. Les routes V2 restent accessibles. Aucune nouvelle dépendance.

## Architecture et fonctionnalités
- Présentation : HTML/CSS/JavaScript local, upload, comparaison, masque PNG, superposition PNG et export JSON (rapport sans images intégrées).
- Transport : API REST synchrone du point de vue client, POST binaire `application/octet-stream`, GET santé et métriques agrégées, documentation OpenAPI `/docs`.
- Sécurité : réutilisation du contrôle V2 du contenu, taille (10 Mio), dimensions (16 MP), format, pages, hôtes et origines, fichiers temporaires ; CSP et en-têtes HTTP ; sérialisation de l'inférence V3 ; liste fermée des modèles ; chargement PyTorch `weights_only=True` via `load_model` ; vérification des empreintes et configurations figées. Ne pas exposer l'API sur Internet ; pas de mécanisme d'authentification multiutilisateur ni de test de charge certifié.
- Métier : SIFT + RANSAC systématique, comparaison facultative avec un réseau M2/M3/M4/M5 ou un contrôle JPEG ; réutilisation du pipeline de phase 4 (prétraitement, seuils et poids inchangés). Score non calibré, masque indépendant de la décision, temps d'inférence et surface suspecte.
- Explicabilité : points et correspondances SIFT, Grad-CAM de classification (descriptif, non causal), aperçus des filtres du cours. Les aperçus ne signifient pas que tous les filtres sont appliqués au modèle.
- Données : aucune image de référence nécessaire ; aucun benchmark brut ni prédiction individuelle servi par les nouvelles routes. Les résultats agrégés proviennent de `results/evaluation_v4/summary.csv`.

## Décision scientifique et limites
M4 reste le candidat scientifique figé. Son FPR de 100 % sur CoMoFoD interne et COVERAGE interdit de le présenter comme un détecteur fiable. SIFT est proposé comme aide pratique après examen des tests, pas comme sélection indépendante confirmée sur de nouvelles données. Aucun diagnostic d'authenticité ni preuve judiciaire. Les modèles CASIA sont intégrés en mode comparatif ; leur diffusion externe dépend des droits applicables. Les contrôles JPEG ne démontrent pas l'élimination du biais de format.

## Démarrage Windows (GPU ou CPU)
```powershell
.\.venv-gpu\Scripts\python.exe -m uvicorn app.api_v3:app --host 127.0.0.1 --port 8000
```
Ouvrir `http://127.0.0.1:8000/v3`. Le profil CPU peut utiliser `.venv-cpu` ; aucun changement de seuil.

## Recette à exécuter
- `python -B -m unittest discover -s tests -v`, `python -m pip check`.
- Vérifier les huit checkpoints via `/api/v3/health` et les 40 lignes de `/api/v3/metrics`.
- Tester le chargement d'une image autorisée, SIFT seul puis M3/M4/M5, comparer les dimensions des masques, afficher Grad-CAM et les correspondances.
- Télécharger et ouvrir le JSON, le masque et la superposition ; vérifier les valeurs et dimensions.
- Tester fichier invalide, taille et origine refusées ; pas de diffusion des images protégées.
- Enregistrer des captures réelles locales de l'interface, de l'API et des tests. Ne pas déclarer la recette navigateur, la latence API ou le déploiement validés sans exécution.

Statut initial : code proposé, validation locale utilisateur requise. Le présent document ne remplace pas la matrice de conformité des deux enseignants.

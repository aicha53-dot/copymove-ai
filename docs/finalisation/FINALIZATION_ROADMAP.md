# Feuille de route — CopyMove Forensic AI

## Acquis au 14 décembre 2026

Besoin et cadrage documentés. Inventaire, EDA, préparation, apprentissage U-Net et comparaison SIFT disponibles pour le périmètre historique. V1 versionnée et V2 locale testée. Phases 0, 1 et 2 terminées. Deux profils Windows vérifiés, 22 tests réussis sur chacun, protocole historique figé. Voir le [bilan de stabilisation](PHASE_01_STABILIZATION.md).

| Phase | Travail dans l’ordre | Preuve pour passer à la suite |
|---|---|---|
| 1 · Référence reproductible (terminée) | Préserver les changements locaux, identifier le code et les artefacts de référence, réconcilier Pillow et les environnements CPU/GPU, consigner l’installation, figer les splits et le protocole externe | Installation propre, 20 tests au minimum sans régression, empreintes identiques, décision écrite sur les neuf exclusions et les seuils |
| 2 · Données (terminée) | Trois fiches corpus et une fiche globale, réserve CASIA figée, deux manifestes et chargeurs vérifiés | [Bilan des données](PHASE_02_DATA_INTEGRATION.md) et résultats de validation |
| 3 · Apprentissage | Vérifier le chargeur et comparer les deux entraînements prévus, avec suivi des graines, des lots et des paramètres | CASIA effectivement consommé, validation CoMoFoD seule, configurations, poids et seuils figés |
| 4 · Évaluation | Tester les modèles gelés, distinguer base et variantes, publier erreurs par scène, textures, tailles et ambiguïtés. Maintenir les métriques externes de localisation indisponibles tant que la convention reste incertaine | Tableaux reproductibles, exemples annotés, limites et résultats négatifs publiés. Aucune optimisation sur les tests |
| 5 · Application | Intégrer la version retenue sur validation, vérifier l’équivalence hors ligne/API, les explications, les exports et les limites de ressources | Recette navigateur et API avec poids réels, contrôles de sécurité, latence et mémoire mesurées sur cible |
| 6 · Livraison | Harmoniser README, architecture, API, rapport et captures. Documenter la restauration des artefacts et le déploiement local, éventuellement conteneurisé | Démonstration depuis une installation vierge, matrice révisée et conformité au PDF du professeur vérifiée |

**GO_CONDITIONAL technique pour la suite.** Données intégrées. Confirmer le périmètre des droits CASIA, contrôler les biais de format et préserver la réserve. Aucune expérience de phase 3 engagée. Le plan CASIA de phase 0 est historique, le protocole V2 prévaut pour la réserve.

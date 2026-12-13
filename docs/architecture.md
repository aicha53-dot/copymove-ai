# CopyMove Forensic AI — Architecture proposée

## 11. Conception de l'application (étapes 8–12, sans implémentation)
**Nom personnalisé : CopyMove Forensic AI.**

```text
Image utilisateur → validation format/taille → prétraitement figé
       → modèle sélectionné → score + masque natif → interprétation → rapport
```

```text
Présentation (interface web envisagée)
              ↓ HTTPS / JSON + multipart
Service API REST (FastAPI envisagé)
              ↓
Service métier : validation, orchestration, interprétation
              ↓
Couche IA : prétraitement + modèle + seuils versionnés
              ↓
Couche stockage : artefacts, logs sans images par défaut
```

| Couche | Responsabilité |
|---|---|
| Présentation | Upload, visualisation image/masque, score, avertissements |
| API REST | Contrat client-serveur ; contrôle des entrées et erreurs |
| Métier | Préparer la requête, orchestrer l'inférence, créer la synthèse |
| IA | Charger le checkpoint et config, reproduire le prétraitement et restaurer la résolution |
| Stockage | Versionner config, poids, manifest et métriques ; conserver les données selon la licence |

### Contrat API proposé
| Méthode / endpoint | Entrée | Sortie |
|---|---|---|
| GET /health | aucune | état du service et version |
| POST /predict | multipart image PNG/JPEG | score, décision, seuil, masque PNG encodé ou référence temporaire, temps, version |
| GET /model-info | aucune | architecture, version, limites, format accepté |

API REST synchrone interne au service ; pas d'API externe nécessaire. Codes 400 (image invalide), 413 (trop volumineuse), 415 (format non accepté), 503 (modèle indisponible). Aucune route n'est implémentée dans ce livrable.

### Intégration et interprétation
Les fonctions `preprocess`, `restore`, `predict`, les classes de réseau et `pipeline_config.json` définissent le comportement à reproduire dans le service. Le checkpoint contient les poids et la configuration ; le score et les seuils sont enregistrés après validation. Ne pas afficher un score de suspicion comme une probabilité d'authenticité. La carte montre les régions à examiner ; une répétition naturelle peut être un faux positif. L'utilisateur doit pouvoir consulter les limites et la version du modèle.

### Sécurité et déploiement (conception)
Vérifier signature réelle du format, décodage et dimensions ; limiter taille, pixels, temps et concurrence ; isoler le traitement ; ne pas charger de poids inconnus ; ne pas enregistrer les images privées sans accord ; HTTPS, authentification si nécessaire, quotas, journalisation minimale. Tester entrées corrompues et images hors distribution. Déploiement envisagé via conteneur CPU/GPU, dépendances figées, endpoint health, tests d'intégration et monitoring. Aucun déploiement ni test de sécurité de l'application réalisé.

**Mise à jour :** le pipeline réutilisable est `src/pipeline.py` et la configuration finale `models/pipeline_config.json`. Les quatre notebooks séparent les étapes scientifiques. Les fonctions `load_pipeline` et `infer` sont les points d’entrée pour une future intégration.

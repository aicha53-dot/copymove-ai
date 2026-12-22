# Phase 2 · Acquisition et intégration des données

CopyMove Forensic AI · Aicha EL BEKALI et Malak ACHARI · 14 décembre 2026

**GO_CONDITIONAL.** La comparaison A/B est prête du point de vue technique. Le train B contient deux classes CASIA et les chargeurs fonctionnent sur les deux profils. Avant une exploitation plus large, clarifier le périmètre des droits CASIA. Pour l’expérience académique suivante, prévoir un contrôle du biais de format et ne pas régler les modèles sur les tests ou la réserve. La distribution COVERAGE corrigée n’a pas pu être certifiée octet par octet. Aucun apprentissage, ajustement de poids, changement de seuil, commit ou push.

## 1. Corpus réellement disponibles

| Corpus | Références attendues hors masques | Actives | Authentiques | Falsifiées | Groupes / scènes | Unions positives distinctes |
|---|---:|---:|---:|---:|---:|---:|
| CoMoFoD | 10 000 | 9 950 | 4 975 | 4 975 | 199 / 41 | 199 |
| COVERAGE | 200 | 182 | 91 | 91 | 91 / 91 | 91 |
| CASIA CMFD | 2 304 | 2 202 | 947 | 1 255 | 947 / 947 | 1 255 |
| Total | 12 504 | 12 334 | 6 013 | 6 321 | 1 237 / 1 079 | 1 545 |

Les deux premiers inventaires contiennent 10 403 et 505 fichiers bruts. Les 5 123 anciens PNG de vérité terrain CASIA 2.0 demeurent à part. Le nouveau dossier data/raw/v2 contient huit fichiers de distribution et de provenance, 2 300 images et 1 313 annotations PNG. Les 991 originaux et 1 309 positifs sont issus de la distribution révisée Pham, sélectionnés avec les listes BusterNet. Les six fichiers GitHub sont contrôlés par les identifiants de blobs. Le HDF5 renvoyait 404, sans incidence sur la voie native. Voir le [guide d’acquisition](DATA_ACQUISITION_GUIDE.md) et les [empreintes locales](../../results/data_audit/downloads.csv).

Le manifeste unified_v2.csv conserve 12 465 lignes, dont 131 exclues. Le registre élargi totalise 170 références écartées, les 131 exclusions et les 39 cas CASIA rejetés avant fusion. Il contient 50 vues C099, 18 vues COVERAGE, quatre IDs positifs sans image exacte, cinq paires à géométrie incertaine, quatorze à cible ambiguë, seize parents sans dérivé admissible, 28 parents en double et 35 dérivés de ces doublons. Aucun exemple de substitution. [Registre](../../results/data_audit/exclusions.csv) et [conventions détaillées, dont les neuf couples](MASK_CONVENTIONS.md).

## 2. Protocole

Les 10 166 lignes de phase 0 sont rapprochées par chemin, empreinte et partition, en traitant robustness comme partie du test initial. La sauvegarde de phase 1 et l’ancien manifeste demeurent inchangés. Les 16 082 fichiers protégés sont identiques au contrôle initial et final, sans ajout interdit. [Rapport d’intégrité](../../results/data_audit/integrity.json). La fusion a été relancée avec égalité des onze empreintes. Les 4 169 paires identiques sur disque, 5 055 paires supplémentaires identiques en pixels et 2 016 paires perceptuelles avant filtrage sont détaillées dans [l’audit de fuite](DATA_LEAKAGE_AUDIT.md). Aucun candidat interpartition actif aux seuils testés, sans garantie universelle d’indépendance.

- A contient 2 198 vues CoMoFoD équilibrées.
- B contient les mêmes vues plus 805 originaux et 1 071 falsifications CASIA, soit 4 074 images.
- Validation commune de 36 images, test interne de 48, robustesse sur 1 152 variantes et test externe sur 182 images.
- Réserve CASIA de 326 images liées à 142 parents, sans analyse exploratoire de contenu pour les choix de modélisation.

Consulter le [protocole figé](SPLIT_PROTOCOL_V2.md) et le [schéma de traitement](PREPROCESSING_PIPELINE.md). Les performances historiques ne concernent pas B.

## 3. EDA et préparation

[Comparaison complète et avenant au cadrage](DATASET_COMPARISON.md), [fiches](../data_cards/UNIFIED_DATASET.md), [notebook exécuté](../../notebooks/06_EDA_V2.ipynb). Dix figures ont été générées dont six agrégées et quatre grilles locales non versionnées. Les plus petites unions, les régions lisses et les objets similaires sont illustrés sans prétendre avoir évalué un nouveau modèle. Les surfaces moyennes sur les positifs BASE hors réserve sont de 5,52 % sur CoMoFoD, 24,38 % sur COVERAGE et 9,53 % sur CASIA. Le format TIFF est fortement associé à la classe positive CASIA. Les performances devront être rapportées aussi sur les formats communs.

## 4. Recette

Le vérificateur contrôle les 12 334 masques actifs, dimensions, valeurs, empreintes, cohérence de classe, unions directionnelles lorsqu’elles existent et survie des positifs à 256. Les scripts et le notebook ne relancent pas les anciens traitements. Les 22 tests historiques et 13 nouveaux passent sur chaque profil. Six lots de quatre images couvrent deux classes et trois corpus, puis des lots directs de quatre et huit images proviennent des manifestes A et B. num_workers=0, transferts CUDA synchronisés. Les quatre GET de la V2 et les deux appels POST comparatifs sur image seule renvoient 200 avec les poids historiques. Le faux positif sur 001_O persiste. Voir [CPU](../../results/data_audit/cpu_tests.json), [GPU](../../results/data_audit/gpu_tests.json) et [synthèse](../../results/audit/phase02_validation.json).

La [matrice](REQUIREMENTS_TRACEABILITY.md) comprend 39 exigences validées, 21 partielles et une manquante. La [feuille de route](FINALIZATION_ROADMAP.md) distingue la préparation de l’apprentissage futur. La V2 applicative reste celle du modèle historique. Les données V2 ne sont pas automatiquement présentées par son interface.

## 5. Fichiers de travail

Ajouts principaux sous configs/data_v2.json, scripts/acquire_v2.py, audit_v2.py, casia_v2.py, merge_v2.py, verify_data_v2.py et eda_v2.py, src/dataset_v2.py, tests/test_data_v2.py, notebooks/06_EDA_V2.ipynb, docs/data_cards, docs/finalisation, results/data_audit, results/eda et results/audit. Les ajouts de données sont cantonnés à data/raw/v2 et data/processed/v2. Mise à jour de .gitignore, README, matrice et feuille de route. Aucun support de cours, image sous licence, environnement ni checkpoint ajouté à l’index Git.

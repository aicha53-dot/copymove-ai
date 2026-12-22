# Partitions V2 figées avant apprentissage

Les fichiers CSV se trouvent sous data/processed/v2. Lire avec pandas et keep_default_na=False pour préserver le marqueur NA. sample_id est unique, original_id est local au corpus, group_id regroupe les dérivés, scene_id les composantes liées. Les champs split, annotation_status et exclusion_reason sont obligatoires pour sélectionner les données. Les versions *_audit.csv sont intermédiaires avant affectation définitive. Utiliser les manifestes finaux, jamais les intermédiaires pour entraîner.

| Sélection | Scènes | Authentiques | Falsifiées | Total |
|---|---:|---:|---:|---:|
| CoMoFoD train inventorié | 28 | 3 925 | 3 925 | 7 850 |
| CoMoFoD validation inventoriée | 6 | 450 | 450 | 900 |
| val.csv, BASE | 6 | 18 | 18 | 36 |
| test.csv, BASE | 7 | 24 | 24 | 48 |
| robustness.csv | mêmes 7 | 576 | 576 | 1 152 |
| external.csv, COVERAGE | 91 | 91 | 91 | 182 |
| CASIA train | 805 | 805 | 1 071 | 1 876 |
| reserve.csv, CASIA | 142 | 142 | 184 | 326 |
| experiment_A.csv | 28 | 1 099 | 1 099 | 2 198 |
| experiment_B.csv | 833 | 1 904 | 2 170 | 4 074 |

Les lignes se recouvrent entre inventaires et sélections. A reprend BASE, JC5, NA2, IB2, BC2, CR2 et CA2 des 157 groupes CoMoFoD train. B ajoute uniquement CASIA train. Les deux variantes auront la même validation CoMoFoD, les mêmes graines, architecture et budget de mises à jour pour isoler l’effet des données. Choisir hyperparamètres et seuils exclusivement sur développement. Les tests CoMoFoD et COVERAGE ont été consultés auparavant.

Après contrôle et déduplication, les scènes CASIA sont triées selon SHA-256 de la chaîne « 42:identifiant_de_scène ». Les 15 % initiaux arrondis, soit 142 familles, forment une réserve suffisante pour un premier contrôle hors développement tout en laissant 805 familles au train. Aucun tirage par image. Empreinte du fichier reserve.csv : 7bc2fe41853074aff4b871a19d2c48dec3355b8026820472ed792584be46e110. Fichier à comparer à results/data_audit/manifest_sha256.json avant tout essai. Ne jamais déplacer un dérivé après examen des scores. Réserve exclue des comparaisons de contenu et des réglages, ouverte uniquement pour un bilan final gelé. Cette réserve reste interne au domaine CASIA.

# Référence historique figée · 14 décembre 2026

Les tests interne et externe ont déjà été consultés. Ils servent de références historiques. Les résultats ci-dessous proviennent des prédictions archivées et d’un recalcul statistique sans apprentissage ni nouvel ajustement.

## Dénominateurs

Le manifeste de 10 166 lignes regroupe les variantes par scène. Les 34 lignes exclues restent hors expérience. Les partitions restent inchangées.

| Lot | Manifeste | Sélection des notebooks 02 à 05 | Authentiques / falsifiées |
|---|---:|---|---:|
| Train CoMoFoD | 7 850 | 157 groupes × 2 classes × 7 versions = 2 198 | 1 099 / 1 099 |
| Validation CoMoFoD | 900 | 18 paires BASE = 36 | 18 / 18 |
| Test interne principal | 1 200 | 24 paires BASE = 48 | 24 / 24 |
| Robustesse | même test | 24 paires × 24 variantes hors BASE = 1 152 | 576 / 576 |
| COVERAGE | 182 | 91 paires complètes, uniquement classification | 91 / 91 |

Le notebook 03 filtre par split et par les listes de data/processed/preprocessing.json. BASE, JC5, NA2, IB2, BC2, CR2 et CA2 couvrent la base et un niveau de chacune des six familles de dégradation. La justification précise du niveau choisi pour chaque famille n’est pas établie. Le retournement aléatoire conjoint reste réservé au train. Le calcul des 2 198 lignes vérifie la sélection du code, sans journal de chaque lot historique. La validation et le test principal sur BASE isolent le cas sans ces dégradations. Les variantes mesurent la robustesse sur les mêmes scènes. Elles ne multiplient pas le nombre de scènes indépendantes. Les 24 groupes du test représentent sept composantes après regroupement.

## Recalcul

scripts/check_baseline.py rapproche les six CSV de prédictions du manifeste par chemin, classe, groupe, scène, partition, variante et empreinte. Il compare les agrégats aux deux fichiers final_metrics et à results/comparison_unet_sift.csv, avec tolérance absolue 10⁻¹² pour les arrondis CSV.

| Méthode interne | VN | FP | FN | VP | Accuracy | F1 | Dice | IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| U-Net RGB | 23 | 1 | 20 | 4 | 56,25 % | 27,59 % | 5,87 % | 3,16 % |
| SIFT + RANSAC | 9 | 15 | 9 | 15 | 50,00 % | 55,56 % | 19,16 % | 14,44 % |

Accuracy = (VP + VN) / 48. F1 binaire = 2 VP / (2 VP + FP + FN). Dice et IoU sont des moyennes arithmétiques des scores individuels sur les 24 véritables positifs au sens de la vérité terrain, y compris les faux négatifs du classifieur. Pour les variantes, le dénominateur pixel est 576. Les masques externes restent de convention incertaine, donc les valeurs externes sont absentes. Les neuf couples déjà exclus pour dimensions incompatibles restent exclus.

## Protocole futur

Les seuils historiques restent 0,38536596298217773 pour le score U-Net, 0,4 par pixel, 8 correspondances SIFT et ratio 0,90. Conserver models/pipeline_config.json et models/sift_config.json avec le checkpoint et le manifeste identifiés dans results/environment/integrity_check.json. Choisir prétraitements, hyperparamètres, modèles et seuils exclusivement sur développement. Aucun choix sur COVERAGE ou le test interne. Pour une évaluation indépendante supplémentaire, réserver avant toute nouvelle expérience un corpus autorisé de scènes inédites avec deux classes et annotations vérifiées. Contrôler les recouvrements par empreintes et revue visuelle, définir les métriques puis ouvrir le test une seule fois après gel. Faisabilité et droits à établir. Aucune nouvelle partition créée.

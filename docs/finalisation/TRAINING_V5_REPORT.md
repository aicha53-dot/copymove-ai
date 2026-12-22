# Entraînements V5 — première série groupée

CopyMove Forensic AI · EMSI · Aicha EL BEKALI et Malak ACHARI · 19 décembre 2026

## Séparation et contrôles avant apprentissage

Le [protocole validé](EXPERIMENTAL_PROTOCOL_V5.md) et les [manifestes corrigés](SCENE_GROUPING_CORRECTION.md) définissent la population. Le chargeur [dataset_v5.py](../../src/dataset_v5.py) vérifie les empreintes, les rôles, la partition historique et les annotations. Son cache d’apprentissage refuse le rôle outer. Les 27 comparaisons de partitions et les sept clés par comparaison donnent zéro intersection. La vérification a relu 12 334 images et 1 917 fichiers de masques. Le précontrôle des neuf manifestes a testé chaque entrée, sans mesurer de performance externe.

|Pli|Groupes apprentissage / calibration / externe|Vues apprentissage|Images calibration|Images externes|
|---|---|---:|---:|---:|
|1|8 / 4 / 7|966|64|104|
|2|9 / 4 / 6|1 008|64|98|
|3|9 / 4 / 6|952|66|104|

Chaque rôle contient autant d’authentiques que de falsifiées. Les variantes ne sont utilisées que pour apprendre. Les 306 images externes sont les deux membres de 153 paires de base sur 19 composantes. Les cas en quarantaine et les anciennes partitions d’évaluation restent exclus. Les contrôles ne garantissent pas l’absence de toute ressemblance non identifiée.

**Tests avant apprentissage.** Les 65 tests ont réussi en 6,057 s sous .venv-gpu, dont [trois tests V5](../../tests/test_v5.py) sur les rôles, l’identité des poids initiaux communs, les dimensions, la perte et la calibration. La suite utilise les répertoires temporaires Windows. Les avertissements de dépréciation TestClient et d’initialisation CUDA n’ont pas entraîné d’échec.

## Comparaison contrôlée

[Environnement](../../results/training_v5/environment.json) · [Script d’apprentissage](../../scripts/train_v5.py) · [Contrôle des six sélections](../../scripts/check_training_v5.py)

RTX 3070 Laptop GPU, PyTorch 2.9.1+cu128, OpenCV 5.1.0, Python 3.13.13. Calcul FP32, TF32 désactivé, cuDNN déterministe, graine 42. Chaque paire M2/M4 partage les poids initiaux des couches communes, les permutations et les retournements horizontaux synchronisés de probabilité 0,5. Chaque lancement réinitialise poids, statistiques et optimiseur. M4 ajoute la similarité cosinus non locale. Aucun poids V4 ou d’un autre pli n’est repris.

RGB natif 512 × 512, médian 3 × 3, réduction à 256 × 256, division par 255. Les images ont trois canaux et les cibles binaires un canal. Le masque valide vaut un partout sur ces images carrées. Les sorties sont une carte de logits par image et un logit global. La segmentation est évaluée après sigmoïde et interpolation bilinéaire à la taille native.

AdamW, taux initial 0,0003, décroissance des poids 0,01, cosinus à chaque mise à jour sur huit époques, lots de huit avec dernier lot conservé. La perte est celle de src/forensic_v3.py, sans modification.

**L = BCE pixel + 0,5 BCE image + moyenne positive de [1 − (2Σpy + 1)/(Σp + Σy + 1)].**

La BCE pixel pénalise aussi les fausses régions sur les authentiques. Le Dice doux pondère le recouvrement des zones positives. Les pertes par époque sont des moyennes de lots, dernier lot inclus avec le même poids. Les historiques enregistrent les trois termes, le total, le taux final, les durées et les métriques internes au point fixe 0,50 / 0,50.

## Sélection définie avant les mesures externes

Une amélioration de perte interne d’au moins 0,001 remplace l’époque retenue. Après au moins quatre époques, trois époques sans amélioration déclenchent l’arrêt, avec plafond de huit. La calibration intervient après ce choix. Pour chacun des 17 seuils image de 0,10 à 0,90 et des 15 seuils pixel de 0,20 à 0,90, par pas de 0,05, chaque composante interne reçoit le même poids.

Admissibilité si FPR ≤ 0,25 et rappel ≥ 0,50. Maximiser ensuite J = 0,5 BA + 0,5 Dice − 0,2 surface relative prédite sur authentiques. À 10⁻⁶ près, priorité au FPR minimal, puis à la surface minimale, à la somme des distances à 0,50 et aux deux seuils croissants. En l’absence de couple admissible, le protocole impose 0,50 / 0,50 à titre diagnostique et interdit la promotion. La colonne selected indique le point utilisé, y compris dans ce cas.

![Pertes par époque et sélection](v5/apprentissage.png)

## Résultats des six entraînements

**Aucun des six essais ne satisfait les deux contraintes de calibration.** Les 1 530 couples évalués ont été conservés dans les six fichiers grid.csv. Tous les checkpoints sont diagnostiques. Les durées de calcul train excluent validation et calibration. Les durées de série par bras incluent ces opérations, hors préparation commune.

|Poids|Époque / total|Perte train|Perte interne|Train (s)|Série (s)|Historique|
|---|---:|---:|---:|---:|---:|---|
|[M2 pli 1](../../results/training_v5/M2_fold1/best.pt)|5 / 8|1,252|1,595|36,6|38,4|[CSV](../../results/training_v5/M2_fold1/history.csv)|
|[M4 pli 1](../../results/training_v5/M4_fold1/best.pt)|5 / 8|1,235|1,676|41,2|43,2|[CSV](../../results/training_v5/M4_fold1/history.csv)|
|[M2 pli 2](../../results/training_v5/M2_fold2/best.pt)|6 / 8|1,147|1,623|45,0|47,1|[CSV](../../results/training_v5/M2_fold2/history.csv)|
|[M4 pli 2](../../results/training_v5/M4_fold2/best.pt)|6 / 8|1,153|1,659|62,5|65,2|[CSV](../../results/training_v5/M4_fold2/history.csv)|
|[M2 pli 3](../../results/training_v5/M2_fold3/best.pt)|6 / 8|1,203|1,578|66,1|68,7|[CSV](../../results/training_v5/M2_fold3/history.csv)|
|[M4 pli 3](../../results/training_v5/M4_fold3/best.pt)|6 / 8|1,225|1,616|90,6|94,0|[CSV](../../results/training_v5/M4_fold3/history.csv)|

Les 48 époques ont utilisé les 5 856 mises à jour prévues. La patience est atteinte à la huitième époque sur le pli 1. Les deux autres plis atteignent la limite de huit avant épuisement de la patience. La série complète avec préparation a pris 364,8 s sur les 1 800 s disponibles. Le maximum alloué mesuré par PyTorch atteint 889,8 Mio. Les durées augmentent au fil de la série, sans mesures suffisantes pour isoler une cause matérielle.

### Pourquoi le calibrage échoue

|Réseau et pli|Rappel maximal si FPR ≤ 25 %|FPR minimal si rappel ≥ 50 %|Seuils image / pixel utilisés|
|---|---:|---:|---|
|M2 · 1|38,5 %|32,1 %|0,50 / 0,50|
|M4 · 1|23,0 %|42,1 %|0,50 / 0,50|
|M2 · 2|24,0 %|70,8 %|0,50 / 0,50|
|M4 · 2|37,5 %|45,8 %|0,50 / 0,50|
|M2 · 3|9,4 %|43,8 %|0,50 / 0,50|
|M4 · 3|13,9 %|56,3 %|0,50 / 0,50|

Ces extrema décrivent uniquement la grille interne prévue. La tête image ne produit aucun point admissible. La tête pixel étant indépendante, aucun seuil pixel ne peut rendre ces décisions admissibles. Le seuil de repli est donc utilisé pour les deux sorties. Les [comparaisons internes](../../results/training_v5/summary/calibration.csv) incluent les anciens seuils M2 (0,55 / 0,80) et M4 (0,20 / 0,80) appliqués aux nouveaux poids. Exemple sur le pli 1, le FPR interne de M4 atteint 90,9 % aux anciens seuils et 42,1 % au point fixe. Les deux dépassent la cible.

À l’époque retenue, la BCE image d’apprentissage varie de 0,226 à 0,293 contre 0,713 à 0,911 en calibration. La baisse de perte train et la remontée tardive de la perte interne sont compatibles avec un ajustement excessif aux scènes vues. Le faible nombre de groupes et la difficulté variable des scènes empêchent d’isoler une cause. Le [retrait descriptif d’un groupe interne à la fois](../../results/training_v5/summary/sensitivity.csv) conserve les seuils figés et ne sert à aucune resélection.

## Traçabilité et arrêt

Le [verrou des six essais](../../results/training_v5/frozen.json) a été produit avant toute inférence externe. Son SHA-256 est `84197322af75007b25617e5f84cdf81aba067f3205b4c6083cec779f3eec2079`. Le contrôle a vérifié chaque fichier de poids, les paramètres, la finitude des tenseurs, la décomposition des pertes, les époques, les 255 lignes de grille par bras et les identifiants de calibration. Les poids locaux sont dans results/training_v5, séparés des archives et ignorés par Git.

Pour contrôler sans entraîner, lancer depuis la racine avec l’interpréteur .venv-gpu les modules `scripts.check_training_v5` puis `scripts.report_v5` via `python -B -m`. Le second régénère les synthèses à partir des prédictions enregistrées. Aucun besoin de relancer les entraînements ou l’inférence. Voir [comparaison hors ajustement](MODEL_COMPARISON_V5.md).


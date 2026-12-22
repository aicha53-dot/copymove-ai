# Protocole expérimental V5 — proposition avant entraînement

CopyMove Forensic AI · EMSI · 19 décembre 2026 · Validation des étudiantes attendue

**Question principale.** À données, optimisation et budget égaux, la similarité non locale de M4 améliore-t-elle la localisation par rapport à M2 sans dégrader la discrimination des images ni multiplier les fausses alertes ?

## 1. Population et séparation

Le [rapport de regroupement](SCENE_GROUPING_CORRECTION.md) décrit les contrôles. Manifeste unifié V5 SHA-256 `e03ed17652b95af06a6b484a020c2d6ec27eb435b0e9e43ee31dde7e5754b057`. Vérifier le registre avant chaque série. Les scripts historiques restent liés à V2. Ne pas les lancer tels quels pour V5. Un futur chargeur dédié devra vérifier le rôle, le pli et l’empreinte avant ouverture des images.

Seul CoMoFoD development est éligible à cette comparaison. Il contient 19 composantes, 153 paires de base et 7 650 vues disponibles. Les variantes partagent les scènes de leur original. CASIA auxiliaire, anciens tests, robustesse, réserve, COVERAGE, exclusions et quarantaine restent hors de tout ajustement, calibration et sélection. Les nouvelles partitions externes de plis mesurent une validation croisée interne au développement. Elles ne constituent pas un test inédit de V4.

|Pli|Groupes ajustement / calibration / externe|Images ajustement|Images calibration|Images externes|Classes externes 0 / 1|
|---|---|---:|---:|---:|---:|
|1|8 / 4 / 7|966|64|104|52 / 52|
|2|9 / 4 / 6|1 008|64|98|49 / 49|
|3|9 / 4 / 6|952|66|104|52 / 52|

[Distribution par transformation et taille](../../results/scene_v5/folds.csv) · [Manifeste de développement](../../data/processed/v5/development.csv)

|Pli|Ajustement|Calibration|Évaluation hors ajustement|
|---|---|---|---|
|1|[fit](../../data/processed/v5/fold1_fit.csv)|[calibration](../../data/processed/v5/fold1_calibration.csv)|[outer](../../data/processed/v5/fold1_outer.csv)|
|2|[fit](../../data/processed/v5/fold2_fit.csv)|[calibration](../../data/processed/v5/fold2_calibration.csv)|[outer](../../data/processed/v5/fold2_outer.csv)|
|3|[fit](../../data/processed/v5/fold3_fit.csv)|[calibration](../../data/processed/v5/fold3_calibration.csv)|[outer](../../data/processed/v5/fold3_outer.csv)|

Le générateur utilise uniquement les métadonnées de développement et une graine 42. Il compare 15 000 répartitions de 7, 6 et 6 composantes. Pour chaque pli, minimiser la somme des écarts relatifs au carré à un tiers des effectifs par transformation et classe de taille, plus 16 fois l’écart relatif au carré sur le nombre de paires. Tailles ≤2 %, ]2,5] % et >5 %. Les cinq transformations et trois tailles sont présentes dans chaque rôle de chaque pli. Les quatre composantes de calibration sont choisies parmi les autres, selon le même critère avec cible 4/19, sans réutilisation entre calibrations. Quatre groupes restent peu nombreux. Publier les résultats par composante et la sensibilité au retrait successif d’un groupe, sans changer les seuils après lecture des résultats externes.

## 2. Comparaison contrôlée

1. **Précontrôle obligatoire.** Exécuter scripts.verify_scenes_v5. Contrôler les dimensions, le padding, les paires et les labels sur les lots fit. Écrire les sorties dans un nouveau répertoire propre à V5, au modèle, au pli et à la graine. Enregistrer versions logicielles, empreintes, ordre des exemples et configuration. Arrêter sur dérive de fichier ou de rôle.
2. **Initialisation.** Six entraînements distincts au maximum, M2 et M4 pour chaque pli. Réinitialiser tous les poids, statistiques BatchNorm, optimiseur et ordonnanceur. Aucune reprise de V3/V4 ou d’un autre pli. Graine 42, mêmes permutations et retournements pour les deux réseaux dans un pli. Pour les couches communes, même initialisation aléatoire de départ. Aucun transfert de poids appris.
3. **Données.** Utiliser exclusivement les sept vues BASE, BC2, CA2, CR2, IB2, JC5, NA2 pour fit. Chaque époque parcourt une fois le manifeste. Calibration et outer utilisent uniquement BASE. Médian 3 × 3, RGB / 255, 256 × 256, proportions conservées, cible binaire au plus proche voisin et retournement horizontal synchronisé de probabilité 0,5 uniquement en apprentissage. Pas de modification d’annotation ni de recompression supplémentaire.
4. **Optimisation.** AdamW, taux initial 0,0003, décroissance des poids 0,01, lot 8, décroissance cosinus par mise à jour sur huit époques, pas de redémarrage. Perte L = BCE pixel sur zone valide + 0,5 BCE image + (1 − Dice doux) moyen sur les positifs. Lissage de Dice égal à 1. Même précision numérique et même configuration CUDA sur les deux bras. Seule la branche de similarité change.
5. **Arrêt et époque.** Journaliser les trois termes et la perte totale train et calibration à chaque époque. Après au moins quatre époques, arrêt après trois époques sans baisse de perte totale de calibration d’au moins 0,001 par rapport au meilleur niveau retenu. Maximum huit. Conserver la première époque atteignant le meilleur niveau selon cette tolérance. Arrêt immédiat si valeurs non finies, perte de masque, partition incohérente ou mémoire insuffisante. Ne pas modifier un seul bras pour contourner un incident. Toute révision du protocole doit être consignée avant reprise.
6. **Gel.** Choisir l’époque avant de rechercher les seuils. Enregistrer les six configurations et leurs empreintes avant toute lecture de performance outer. Un seul passage de mesure par candidat figé sur son pli externe. Aucun retour de ces mesures vers l’apprentissage, les transformations ou la calibration.

## 3. Seuils et métriques préspécifiés

Ramener la carte après sigmoïde à la résolution native, sans padding, par interpolation bilinéaire. Seuil image et seuil pixel indépendants, comparaison ≥. Les valeurs ci-dessous sont un plan de recherche futur, sans changement de l’application.

* Grille image de 0,10 à 0,90 par 0,05. Grille pixel de 0,20 à 0,90 par 0,05. Rechercher sur calibration interne uniquement, à partir de scores et cartes en cache. Publier aussi le point de repère fixe 0,50 / 0,50 et les seuils historiques de chaque architecture en lecture comparative sur les nouveaux réseaux.
* Calculer d’abord par composante le rappel et le FPR image, le Dice brut moyen des falsifiées et la surface moyenne prédite sur les authentiques divisée par la surface native. Donner le même poids à chaque composante. BA = (rappel + 1 − FPR)/2. Dice = 2VP/(2VP + FP + FN) au niveau pixel. Un masque vide sur une positive vaut zéro.
* Admissibilité en calibration : FPR macro ≤0,25 et rappel macro ≥0,50. Parmi les couples admissibles, maximiser J = 0,5 BA + 0,5 Dice − 0,2 surface authentique. En cas d’égalité à 10⁻⁶ près, privilégier le plus faible FPR, puis la plus petite surface authentique, puis les seuils les plus proches de 0,50, puis l’ordre croissant image et pixel. Une alarme systématique échoue au plafond de FPR.
* Si aucun couple n’est admissible, enregistrer cet échec. Évaluer le point fixe 0,50 / 0,50 à titre diagnostique dans le pli concerné et interdire la promotion de ce candidat. Aucune relaxation postérieure des contraintes.
* Critères principaux hors ajustement : BA et Dice macro sur les 19 composantes, avec FPR et rappel comme contraintes. Produire aussi spécificité, précision, F1, matrice, ROC-AUC, AP, IoU, précision et rappel pixel, Dice annulé pour les faux négatifs, surface sur authentiques, durée et mémoire. Fournir les résultats par pli, par scène et par image. Calculer les AUC séparément par pli pour éviter de comparer directement les échelles de réseaux distincts.

## 4. Règle de décision avant résultats

Un candidat est éligible si la calibration réussit dans les trois plis et si les prédictions externes regroupées par scène atteignent BA ≥0,60, FPR ≤0,25 et rappel ≥0,50. Pour préférer M4 à M2, exiger en plus un gain absolu de Dice macro ≥0,03, une baisse de BA ≤0,01, aucune hausse du FPR et un gain de Dice dans au moins deux plis sur trois. Sinon conserver M2 comme référence expérimentale s’il est admissible, ou conclure à l’absence de candidat validé. Aucun déploiement automatique.

Comparer les différences sur les mêmes composantes. Rapporter un intervalle descriptif par rééchantillonnage apparié de 10 000 tirages de scènes, graine 42. Ne jamais tirer les variantes comme observations indépendantes. Les ensembles d’apprentissage se recouvrent et une seule graine d’apprentissage est prévue. Cet intervalle ne capture pas toute la variabilité. Si l’intervalle du gain inclut zéro, qualifier le gain d’incertain. La sélection sur ces plis impose une confirmation indépendante avant toute affirmation de supériorité générale.

**Comparaison avec V4.** La comparaison principale oppose deux architectures réentraînées sous V5. Un ancien checkpoint a pu voir les scènes externes de ces plis. Ses résultats V4 restent dans une colonne historique séparée, avec effectif, partition et seuil d’origine. Toute comparaison appariée ultérieure avec un ancien checkpoint exige les mêmes images, des scènes sans exposition pour les deux modèles, une configuration gelée et un protocole pixel identique. Les six paires internes historiques restantes sont déjà connues et insuffisantes pour une conclusion. Ne jamais présenter les anciennes vues train en nouveau test indépendant.

## 5. Budget et point d’arrêt

RTX 3070, un seul processus d’entraînement à la fois. À lot 8 et sans abandon du dernier lot, les trois plis représentent 121, 126 et 119 mises à jour par époque. Plafond de 2 928 mises à jour par architecture, 5 856 au total. Les historiques complets à 275 mises à jour par époque demandaient environ 124 s pour M2 et 138 s pour M4 sur huit époques. L’extrapolation au nombre de mises à jour donne environ six minutes pour les deux séries cumulées hors frais fixes. Réserver **20 à 30 minutes** avec chargement, contrôle, calibration et évaluation. Estimation à vérifier sur le premier pli. Suspendre à 30 minutes de calcul cumulé et documenter les essais incomplets. Aucun balayage de filtres, de pertes, de résolutions ou de graines dans ce budget.

**État actuel.** Seuls les manifestes, la séparation des groupes, la restauration et les vérifications sont réalisés. Le futur chargeur et les entraînements attendent validation. Aucun résultat V5 de performance n’existe.


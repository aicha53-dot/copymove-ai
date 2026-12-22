# Masques V2 et admissibilité

Les PNG dérivés de data/processed/v2/masks sont monocanaux uint8 de valeurs **0 et 1**. Pour l’affichage seulement, étendre la plage à 255. Chaque authentique validée référence un masque nul partagé par taille. Une falsification sans région valide est exclue. Le champ NA signifie inconnu ou non applicable. Les régions sont mesurées en pixels sur la grille native. Composantes à huit voisins. Les unions sont vérifiées avant et après écriture.

## CoMoFoD

Les conventions [publiées](https://www.vcl.fer.hr/comofod/comofod.html) distinguent M, zones colorées, et B, référence d’évaluation. Les plans de couleur de B sont contrôlés identiques et binaires, avec alpha ignoré comme dans le lecteur historique. M ne fournit pas de code directionnel universel. Les chemins source et destination restent NA. Les 199 B admis sont réutilisés pour les dégradations photométriques. Le support non noir de M sert uniquement à comparer les annotations, jamais à construire une cible. Voir results/data_audit/comofod_alignment.csv.

C099 montre une pile de livres reproduite sur une autre étagère. M et B présentent deux régions cohérentes visuellement. Le fichier B possède 126 triplets RGB différents et des canaux inégaux. Le fichier readme.txt indique 5 316 et 3 844 pixels, échelle 85 %. Un seuil exploratoire sur le maximum des canaux à 127 donne 5 216 et 3 844, tandis que le simple support non noir donne 5 304 et 3 844. La frontière exacte ne peut être justifiée. Aucune cible dérivée, les 50 vues du groupe restent exclues. Grille locale local_C099.png.

## COVERAGE

La notice distingue copy (source), forged (destination) et paste (objet similaire couvert). Seuls les deux premiers alimentent l’union. Les trois masques sont contrôlés séparément sur la grille de la falsification. Pour les 91 paires compatibles, source et cible sont non vides. La différence absolue de luminance est concentrée en moyenne à 99,96 % dans forged, avec minimum de 96,69 % sur V009. Cette mesure conforte la destination sans prouver à elle seule les frontières de la source.

| ID | Original et falsification, px | copy, forged et paste, px | Balises original / faux |
|---|---|---|---|
| 41 | 588 × 376 | 715 × 376 | 14 / 19 |
| 48 | 516 × 476 | 516 × 626 | 24 / 25 |
| 55 | 485 × 158 | 808 × 264 | 19 / 19 |
| 56 | 576 × 214 | 720 × 267 | 19 / 19 |
| 57 | 551 × 342 | 641 × 342 | 19 / 19 |
| 58 | 565 × 401 | 685 × 401 | 19 / 19 |
| 59 | 526 × 477 | 526 × 547 | 24 / 25 |
| 61 | 542 × 484 | 792 × 484 | 24 / 25 |
| 95 | 579 × 314 | 724 × 392 | 24 / 25 |

Les 45 fichiers se décodent. Orientation 1 partout et 14 balises par masque. Ni l’orientation ni l’inspection visuelle des neuf panneaux ne prouvent une transformation unique. Aucun recalage arbitraire. Empreinte de chaque fichier et dimensions dans coverage_pairs.csv. La notice locale inclut le correctif du 27 septembre 2017, sans preuve d’identité complète avec la distribution corrigée. Les futures moyennes Dice et IoU externes devront être calculées sur les 91 positifs avec l’union, en incluant les faux négatifs. Publier séparément la surface faussement positive des authentiques. Les anciens scores externes de localisation restent absents.

## CASIA CMFD

Dans les 1 313 PNG GT_Mask, chaque pixel a un seul canal à 255. Le bleu est le fond. Le notebook décrit les plans du tenseur Y, qui ne suffisent pas pour interpréter le PNG brut. Le contrôle par différence absolue maximale entre canaux de l’original et du faux indique sur les 1 290 paires admissibles une moyenne de 84,00 dans le rouge, 1,90 dans le vert et 1,47 dans le fond. **Rouge = destination, vert = source** dans les PNG lus en RGB. En BGR OpenCV, les indices sont 2 et 1. L’union est indépendante de cet ordre.

Huit parents ont nécessité une rotation diagnostique de 90° ou 270° sans interpolation, uniquement pour comparer les images. L’erreur moyenne du fond retenue devait être inférieure à 5 et quatre fois plus faible que l’autre orientation. Les fichiers, les masques et les entrées du réseau ne sont pas tournés par ce diagnostic. Écarter les cas où la moyenne de la destination ne dépasse pas trois fois chacune des deux autres moyennes ou celle du fond dépasse 10. Ces seuils sont des règles conservatrices de contrôle des paires, sans lien avec la décision du modèle. Les couleurs n’ont jamais été fusionnées par un simple test non noir.

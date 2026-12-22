# Protocole V3 · préenregistrement avant calcul

CopyMove Forensic AI · Aicha et Malak · 14 décembre 2026. Voir configs/training_v3/protocol.json. La sélection porte exclusivement sur la validation CoMoFoD BASE. Aucun test, aucune réserve, aucune métrique historique de test dans les décisions. Les empreintes des fichiers réservés sont lues pour intégrité seulement.

## Données et droits

Les 2 198 vues de A proviennent du train historique. B contient les mêmes vues et les 1 876 CASIA train. Les essais B sont bloqués tant que les droits académiques des images et annotations ne sont pas établis. Les seules analyses de B prévues sans apprentissage sont descriptives sur les lignes train. La réserve CASIA et COVERAGE sont interdits. Les 36 images BASE (18 paires, 6 scènes) servent à sélectionner les réglages. Les 864 autres vues de validation servent après gel de contrôle de sensibilité, sans modifier le choix. Ne pas assimiler cette validation réutilisée à une évaluation indépendante.

## Étapes fixées

1. Diagnostic sur quatre paires BASE de A répétées, 100 mises à jour par architecture à 256. Contrôle des gradients et de la capacité à mémoriser. Aucun de ces poids n’est candidat final.
2. Pilotes sur 80 paires BASE du train tirées une fois avec graine 42. M2, lots de 8, 3 époques, 60 mises à jour par pilote. Comparer BCE, BCE + Dice puis BCE pondérée + Dice en RGB. Le poids est la racine du rapport fond/union du sous-ensemble d’apprentissage pour atténuer le déséquilibre sans utiliser les annotations de validation. Dice uniquement sur les positifs, BCE sur tous les pixels valides, tête image pondérée à 0,5 partout. Pas de focal ou Tversky prévu sans indication supplémentaire.
3. Avec la perte gagnante, reprendre le pilote RGB et comparer CLAHE, gaussien, médian, bilatéral et NLM à budget identique. Si la mémoire disponible et la stabilité le permettent, comparer le réglage gagnant à 384 avec le même nombre de mises à jour. Choisir la résolution par le même critère. Aucune optimisation sur l’apparence visuelle.
4. Réinitialiser M2 et M4 sur A complet. Même graine 42, ordre commun, retournement horizontal conjoint de probabilité 0,5, AdamW à 0,0003, décroissance cosinus par pas, lots de 8, 275 pas par époque avec dernier lot incomplet. Maximum 8 époques, patience 7. En cas de ressources suffisantes, répliquer les deux avec une deuxième graine sans remplacer le candidat principal sur cette base. Utiliser FP32 et TF32 CUDA pour les convolutions. Reprise depuis la dernière époque complète. Les pilotes et les historiques sont exclus du choix final.
5. M3 et M5 sont les homologues B. À autorisation établie, garder exactement 275 mises à jour par intervalle de validation, avec ordre mélangé persistant pour couvrir B, mêmes budgets et initialisations appariées. Le contrôle JPEG symétrique est distinct de l’effet principal A/B. Aucun réglage par les tests. Pas de fusion sans preuve de complémentarité.

## Sélection

Seuils image et pixel de 0,05 à 0,95 par pas de 0,05. Sur chaque époque, maximiser 0,5 F1 image + 0,5 Dice macro des falsifications − 0,2 taux de fausses alertes − 0,2 surface moyenne faussement segmentée sur les authentiques. Poids égaux pour les deux tâches. Les deux pénalités découragent les décisions systématiquement positives et les grands masques sans justification. En cas d’égalité, premier seuil croissant et première époque, puis ordre déclaré des candidats. Pas de post-traitement, pas de suppression de composantes et pas de masquage par la décision image. Restaurer les probabilités à la taille native avant seuil. Dice et IoU sur chaque falsification, même manquée. Rapporter séparément micro pixel, macro image et moyenne non pondérée des scènes. Les petits effectifs et la multiplicité des choix limitent la portée des écarts.

Référence des données autorisées : Tralić, Župančić, Grgić et Grgić, CoMoFoD – New Database for Copy-Move Forgery Detection, ELMAR 2013, p. 49–54. Usage de recherche local, sans diffusion d’images.

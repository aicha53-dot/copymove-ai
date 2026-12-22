# CopyMove Forensic AI — Audit de correction

EMSI · Aicha EL BEKALI et Malak ACHARI · 19 décembre 2026 · Phase 0

**GO pour l’analyse descriptive des erreurs. NO-GO pour présenter M4 comme détecteur fiable, remplacer le modèle ou certifier la recette.** L’objectif était de distinguer défaut d’implémentation, erreur de décision et défaut de généralisation avant toute intervention. Seul ce rapport est ajouté. Aucun apprentissage ni recherche de seuil sur les tests.

## Registre des anomalies

|Gravité|Observation vérifiée|Conséquence et action proposée|
|---|---|---|
|Critique|M4 signale 24/24 authentiques et 24/24 falsifiées en interne. En validation déjà 13/18 faux positifs.|Une alerte permanente est inutilisable. Prévoir une contrainte explicite de FPR et autoriser le rejet de tous les candidats.|
|Critique|Dice interne de M4 0,0252 contre 0,2508 en validation. Rappel pixel moyen interne 0,01965.|La décision image et la segmentation sont distinctes. Étudier les zones manquées même si le score image est élevé.|
|Élevée|36 images de validation de base sur 6 scènes servent à sélectionner perte, filtre, résolution, époque, seuils et architecture. Une seule graine principale.|Risque de sélection optimiste. Contrôler la stabilité par scène, puis sur des groupes internes au train avant un nouvel entraînement complet.|
|Élevée|CASIA train contient 845 TIFF positifs et aucun TIFF négatif.|Le format prédit partiellement le label. Comparer à format commun en validation et conserver les originaux.|
|Élevée|Les quatre partitions V4 ont déjà des résultats, y compris la réserve CASIA.|Aucune réserve inédite identifiée parmi ces partitions. Conserver V4 comme référence historique.|
|Bloquante pour la recette|Échec de test_lock sur le notebook 05.|Retrouver la version inventoriée et comparer cellules et sorties avant toute révision de l’inventaire.|
|Moyenne|Le calcul V3 de surface divise par 512². La commande autonome open_candidate vise par défaut un frozen_A.json absent de configs/training_v3.|Division correcte pour la validation CoMoFoD actuelle seulement. Utiliser la surface native pour toute extension. Documenter le chargement V4 utilisé par l’API.|

## Résultats historiques contrôlés

Relecture de results/evaluation_v4/{frozen_protocol.json,summary.csv,status.json} et des 40 CSV individuels. Les décisions correspondent à score ≥ seuil. Les matrices et le Dice moyen des positifs concordent avec les synthèses, contrôles JPEG compris. Tableau limité aux six versions nominales, test interne de 48 images. Les médianes sont données dans l’ordre authentique puis falsifiée. M1 compte des correspondances géométriquement cohérentes. Les scores neuronaux ne sont pas des probabilités calibrées.

|Modèle|Seuil image / pixel|Médianes|VN / FP / FN / VP|FPR|F1|Accuracy équilibrée|AUC ROC|Dice / IoU|
|---|---|---|---|---:|---:|---:|---:|---|
|M0|0,385366 / 0,40|0,230 / 0,275|23 / 1 / 20 / 4|0,042|0,276|0,563|0,549|0,059 / 0,032|
|M1|8 / géométrie|9 / 10|9 / 15 / 9 / 15|0,625|0,556|0,500|0,571|0,192 / 0,144|
|M2|0,55 / 0,80|0,715 / 0,694|1 / 23 / 1 / 23|0,958|0,657|0,500|0,497|0,074 / 0,044|
|M3|0,60 / 0,85|0,595 / 0,605|16 / 8 / 9 / 15|0,333|0,638|0,646|0,554|0,012 / 0,007|
|M4|0,20 / 0,80|0,628 / 0,638|0 / 24 / 0 / 24|1,000|0,667|0,500|0,601|0,025 / 0,015|
|M5|0,65 / 0,70|0,611 / 0,593|18 / 6 / 18 / 6|0,250|0,333|0,500|0,389|0,025 / 0,014|

### Pourquoi M4 déclenche partout

En validation, scores authentiques min/médiane/max 0,1977 / 0,7452 / 0,9151 et falsifiés 0,2079 / 0,7470 / 0,9209. Le seuil 0,20 conserve les 18 positifs mais seulement 5 vrais négatifs. En interne le minimum authentique vaut 0,4556 et le minimum falsifié 0,4149. **Tous dépassent le seuil gelé.** Le chevauchement et l’AUC de 0,601 indiquent une séparation limitée sur ces sept scènes. Aucune inversion globale des labels n’est nécessaire pour expliquer le résultat.

Dans src/metrics_v3.py, le critère est J = 0,5(F1 + Dice) − 0,2(FPR + surface moyenne sur authentiques). La recherche image et pixel est séparable. À classes équilibrées, tout déclarer positif donne F1 = 2 × 24 / (48 + 24) = 2/3, donc une contribution image de 0,133 contre 0 pour tout déclarer négatif. La pénalité seule ne garantit aucune spécificité. Un seuil image différent ne modifie pas le Dice brut, calculé avant filtrage par la décision.

Dans results/training_v3/v3_01/M4_42/history.csv, la perte train tombe de 1,769 à 0,545 en huit époques. J culmine à 0,347 à l’époque 4 puis finit à 0,295. Le Dice validation termine à 0,182. Surapprentissage plausible, sans preuve causale. Les seuils varient par époque et la perte validation comparable manque. Les diagnostics sur petit lot atteignent des Dice de 0,787 et 0,892 pour M2 et M4. Ils démontrent la capacité à ajuster ce lot seulement.

## Données, masques et indépendance

Lecture des notebooks 01 à 06, en particulier des cellules de partition, apprentissage et évaluation, du pipeline historique, des scripts V2/V3/V4, des conventions de masques et du protocole de partition. Les notebooks 01–05 passent par src/pipeline.py et, pour M1, src/sift_detector.py. Le 06 exploite V2. Ne pas confondre les deux générations de manifestes.

* data/processed/v2/unified_v2.csv contient 12 334 lignes actives. Aucune discordance entre label et présence de pixels. Relecture des 1 917 chemins de masques union distincts avec OpenCV, contrôle SHA-256, dimensions natives, valeurs 0/1 et somme des pixels sur une ligne par chemin. Aucun écart. Les authentiques partagent des masques nuls. Cela ne valide pas visuellement chaque contour ni le sens source/destination. CoMoFoD utilise B et exclut C099 ambigu. Les annotations exclues restent exclues.
* Après regroupement test et robustesse, aucun group_id, scene_id, pixel_hash ou image_sha256 renseigné ne traverse deux partitions actives. Aucun SHA-256 des images train ou validation du manifeste historique ne figure dans les quatre partitions évaluées V4. Contrôle sur les empreintes enregistrées, sans recalcul intégral des images ni garantie contre les quasi-doublons. Les 1 152 variantes de robustesse partagent les 24 groupes et 7 scènes du test. COVERAGE reste externe (182 images, 91 groupes), CASIA réserve compte 326 images et 142 groupes.
* CoMoFoD compte 7 850 vues train et 900 vues validation. L’expérience A utilise 2 198 images, 1 099 positives, 157 groupes et 28 scènes. B ajoute 1 876 images CASIA, donnant 2 170 positives sur 4 074 images et 833 scènes. La validation principale utilise 18 paires de base. Un faux positif y déplace le FPR de 5,56 points. Les variantes ne sont pas indépendantes.
* Part native des pixels positifs, somme des surfaces positives divisée par la somme des surfaces image, authentiques comprises, A 2,83 %, B 3,39 %, validation 0,97 %. Le fond domine même dans A équilibré en images. Dans resolution_check.csv, les 157 groupes A et 18 de validation conservent tous un masque positif à 256 et 384. Minimum A de 168 puis 396 pixels. Une composante fine peut néanmoins disparaître par échantillonnage au plus proche voisin.
* formats.csv donne pour CASIA 785 JPEG et 20 BMP authentiques, 226 JPEG et 845 TIFF falsifiés. M4 nominal apprend sur A seul, donc CASIA ne peut expliquer directement son FPR. Les contrôles JPEG85 recompressent aléatoirement la moitié des vues en espérance. Les traces de compression antérieures peuvent persister.

## Chaîne numérique et expériences existantes

M0 est le U-Net historique RGB à score dérivé de la carte. M1 utilise 1 800 points maximum, distance 18 px, ratio de Lowe 0,90, RANSAC affine à 3 px sur image réduite, disques de rayon 6–22 et fermeture elliptique 9 × 9. La fermeture raccorde des supports locaux et peut déborder. Des motifs répétés peuvent satisfaire la géométrie. Leur contribution aux 15 faux positifs reste à mesurer.

M2/M3 sont les U-Net à deux sorties A/B, M4/M5 ajoutent les quatre meilleures similarités cosinus hors voisinage 3 × 3 à résolution 32 × 32. Dans src/forensic_v3.py, entrée B×3×256×256, masque valide B×1×256×256, réorganisation en 12 canaux à 128, sortie masque B×1×256×256 et score B. Ici B désigne la taille du lot. Le maximum et la moyenne des caractéristiques alimentent la tête image. Cette tête peut répondre à un contexte global sans délimiter la copie.

scripts/train_v3.py et train_enriched.py utilisent le prétraitement partagé avec src/infer_v3.py pour les modèles nominaux, médian 3 × 3, RGB / 255, proportions conservées, padding et retournement horizontal synchronisé. Image réduite par moyenne de surface, masque au plus proche voisin. BCE sur logits, sigmoïde pour Dice et inférence, retrait du padding puis interpolation bilinéaire des scores avant seuil pixel. Aucun double passage sigmoïde identifié. Le cache A suppose des carrés sans padding, hypothèse valide ici.

Pour une probabilité p et une cible y, BCE = −y log p − (1−y) log(1−p). La perte dite dice additionne BCE pixel valide, 0,5 BCE image et, sur les falsifiées, 1 − (2Σpy + 1)/(Σp + Σy + 1). La variante weighted conserve Dice et multiplie le terme positif pixel par √((1−f)/f), f étant la fraction positive. La pondération peut augmenter les faux positifs. Ces pilotes ne comparent donc pas Dice seul à BCE seule.

Dans v3_01/runs.csv, objectifs pilotes RGB BCE 0,183, BCE + Dice 0,207, pondérée + Dice 0,174. Avec BCE + Dice, CLAHE 0,194, gaussien 0,186, médian 0,219, bilatéral 0,196, NLM 0,178. Médian 384 atteint 0,193. Le médian 256 est le choix historique sur ce critère. Son Dice pilote de 0,076 reste inférieur au RGB 0,119. Pas de supériorité générale démontrée.

## Vérification technique et reproductibilité

* Empreintes des neuf fichiers de poids conformes au protocole V4. Chargement strict des huit réseaux V3, configurations JSON lues en UTF-8 et seuils conformes. Rejeu CPU de src.infer_v3.infer_rgb sur les 36 images de val.csv pour chaque réseau, rapprochement par sample_id avec les validation.csv. 288/288 décisions identiques, écart absolu maximal de score inférieur à 0,00049 et de fraction de surface inférieur à 0,000073. Contrôle de surface uniquement, sans preuve d’égalité pixel à pixel.
* app/api_final.py sert index_final.html et reprend les routes API de V3. SIFT est la première méthode et M4 le candidat scientifique. L’interface regroupe tableau de bord, analyse et contenus scientifiques. Le rapport global reprend la première méthode. En comparaison il faut identifier clairement la méthode qui porte chaque décision. Limites présentes dans app/api.py et api_v3.py, flux de 10 Mio, 16 millions de pixels, vérification Pillow, PNG/JPEG/TIFF/BMP, contrôle des poids et configurations. Revue statique, sans recette navigateur, charge ni validation complète des exports à ce stade.
* Commande Windows depuis la racine : `.\.venv-gpu\Scripts\python.exe -B -m unittest discover -s tests`. Premier essai perturbé par les permissions des dossiers temporaires. Rejeu avec accès normal le 19 décembre 2026, 62 tests en 4,692 s, 61 réussis, un échec dans tests/test_data_v2.py ligne 73. Les manifestes passent le verrou. Seul notebooks/05_SIFT_RANSAC.ipynb diffère dans la liste files de results/environment/integrity_check.json. SHA-256 attendu a778d3c33a6142cebf1a33e5a316cc595fee9bb8b26352034b0248b808bf83e8, actuel 425a57bd96398915fe81e74a24db215ff0b9ba5bfe799635f4a3a04f50083fb8, identique à HEAD. La conversion LF vers CRLF ne restitue pas la référence. Origine indéterminée. Aucun verrou modifié.

## Décision pédagogique

Pour la soutenance, illustrer avec 24 photos intactes et 24 modifiées. Une alarme qui sonne 48 fois retrouve toutes les copies et se trompe sur chaque photo intacte. Son rappel vaut 100 %, sa spécificité 0 % et son accuracy équilibrée 50 %. Le masque répond à une autre question, celle de l’emplacement.

Phase suivante proposée en lecture seule des résultats, avec courbes par classe, erreurs par scène, texture, taille et dégradation. Avant toute calibration, fixer sur le développement un plafond de FPR et une règle combinant accuracy équilibrée et Dice, publier aussi la dispersion par scène. Ne sélectionner aucun seuil sur V4. Aucun réentraînement lancé. À titre de repère, les huit époques M4 historiques totalisent 137,7 secondes hors préparation selon history.csv. Un nouveau budget devra inclure cache, validation et répétitions.

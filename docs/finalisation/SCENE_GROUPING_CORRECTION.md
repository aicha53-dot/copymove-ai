# Regroupement des scènes V5 et vérifications

CopyMove Forensic AI · EMSI · Aicha EL BEKALI et Malak ACHARI · 19 décembre 2026

**Décision.** Trois plis groupés réalisables sur 19 composantes CoMoFoD de développement. Les partitions historiques ont déjà été consultées. Aucun test indépendant inédit n’a été créé. Aucun entraînement réalisé.

## Origine et périmètre du contrôle

Le manifeste V2 utilisé par V4 et les dix autres manifestes protégés ont été vérifiés contre results/data_audit/manifest_sha256.json. Les résultats et manifestes historiques sont conservés. Le [nouveau manifeste](../../data/processed/v5/unified_v5.csv) conserve les 12 465 lignes et toutes les colonnes source, avec scene_id et split historiques renommés old_scene et old_split. Les nouvelles colonnes sont scene_id, split, fold et role_1 à role_3. Les 131 lignes déjà exclues ne participent à aucune expérience. Les annotations et les pixels ne changent pas.

### Comment les liens ont été établis

1. Utiliser les originaux BASE actifs, dédoublonnés par pixel_hash. Les 1 095 vues examinées sur planches locales se répartissent entre 57 CoMoFoD, 947 CASIA et 91 COVERAGE. Les miniatures servent au repérage. Les variantes, falsifications et originaux suivent le même group_id. Les anciens groupes de scènes sont conservés comme unités minimales.
2. Comparer les distances de Hamming des pHash et dHash sur tous les couples d’originaux. Garder comme candidats pHash ≤10 ou dHash ≤8. Compléter par les voisins de descripteurs SIFT dans un index FLANN global (jusqu’à 180 descripteurs par vue, cinq voisins, au moins 12 votes cumulés). Les empreintes globales peuvent manquer une rotation ou un recadrage.
3. Vérifier par géométrie tous les couples internes CoMoFoD et COVERAGE, les candidats précédents et les cinq voisins suivants de chaque identifiant CASIA trié. Sur les [10 712 couples examinés](../../results/scene_v5/geometry.csv), utiliser SIFT, au plus 800 points demandés pour CoMoFoD et 400 ailleurs, correspondances réciproques, ratio 0,78 puis homographie RANSAC à 3 pixels. Les colonnes area_a et area_b mesurent la fraction de l’image couverte par l’enveloppe convexe des points retenus. Ces réglages sont propres au rapprochement entre fichiers. Le détecteur M1 reste intact.
4. Examiner les couples saillants sur planches, y compris les couples entre anciennes scènes à partir de sept inliers. Comparer plusieurs repères fixes, leur disposition, la couverture spatiale et les motifs répétitifs. Ce nombre sert au tri visuel et ne déclenche pas une fusion. Le [registre des décisions](../../scripts/scene_links_v5.csv) consigne 24 liens confirmés, 20 regroupements de précaution et quatre rejets illustratifs. Les autres candidats sans preuve retenue restent séparés. Les liens redondants au sein d’une composante ne sont pas tous nécessaires dans le registre.
5. Construire les composantes connexes par union des anciennes scènes, group_id, empreintes exactes d’images et liens confirmed ou guard. Le plus petit identifiant lexical représente la composante. Une précaution impose de rester dans la même partition sans certifier que le lieu est identique. L’identifiant n’est donc pas un décompte de lieux physiques garantis.

|Exemple|Constat|Conséquence|
|---|---|---|
|C001, C010, C012|Gare et statues, 34 inliers puis 86 sur les deux liens successifs|C012 rejoint C001 par transitivité. Ensemble en quarantaine.|
|C003, C109, C007|497 inliers sur maison et volets. Les tuiles de C007 restent ambiguës.|C003 et C109 confirmés, C007 rattaché par précaution.|
|C013, C014, C036|100 inliers sur le parking, support plus localisé sur la toiture voisine|Une seule unité de séparation.|
|CASIA arc_20046 et nat_20031|Même port vu avec rotation, 60 inliers|Fusion malgré des distances pHash et dHash de 30.|
|CASIA art_00087 et art_00090|Huit inliers sur des emballages répétitifs, contextes différents|Rejet.|
|CASIA nat_00016 et pla_20045|Distance dHash de sept, littoral et lac distincts|Rejet.|

Les décomptes diffèrent de la phase 1 car la recherche réciproque et le ratio ont changé. Ce contrôle est indépendant des scores des modèles. La recherche CASIA et inter-corpus est présélectionnée. Des liens visuels non détectés restent possibles. La revue n’est pas une double annotation indépendante.

## Avant et après

Les unités « groupes » correspondent aux identifiants d’origine. Une origine CASIA peut avoir plusieurs falsifications. Les images de robustesse sont comptées avec leur base. Les lignes historiques ci-dessous sont actives avant quarantaine.

|Corpus|Groupes d’origine|Anciennes scènes|Composantes V5|Développement ou auxiliaire|Historique conservé hors conflit|Quarantaine|
|---|---:|---:|---:|---:|---:|---:|
|CoMoFoD|199|41|25|19|3|3|
|CASIA CMFD|947|947|922|780|134|8|
|COVERAGE|91|91|88|0|88|0|
|Total|1 237|1 079|1 035|799|225|11|

**Règle conservatrice.** Train et validation historiques CoMoFoD peuvent être redistribués uniquement pour des modèles neufs. Test et robustesse forment une même famille. Dès qu’une composante relie développement et évaluation, tous ses membres vont en quarantaine, y compris ceux du côté test. Les exclusions historiques restent exclues. Une ligne exclue peut encore porter l’identifiant d’une scène active, ce qui ne la rend jamais admissible.

|Origine historique|Lignes avant|Destination V5 hors conflit|Lignes retenues|Quarantaine|
|---|---:|---|---:|---:|
|CoMoFoD train|7 850|development|6 850|1 000|
|CoMoFoD validation|900|development|800|100|
|CoMoFoD test de base|48|historical_test|12|36|
|CoMoFoD robustesse|1 152|historical_test|288|864|
|CASIA train|1 876|auxiliary|1 838|38|
|CASIA réserve|326|historical_reserve|307|19|
|COVERAGE externe|182|historical_external|182|0|
|Total actif historique|12 334|Hors quarantaine|10 277|2 057|

Les trois composantes CoMoFoD bloquées sont C001–C010–C012, C017–C018 et C023–C035. Le test de base résiduel contient uniquement six paires de C016, C030 et C171. Il est trop petit pour conclure. Les 780 composantes CASIA auxiliaires sont écartées des trois plis CoMoFoD. Leur utilisation future nécessitera un protocole par domaine.

[Table des partitions](../../results/scene_v5/partitions.csv) · [Transitions détaillées](../../results/scene_v5/transitions.csv) · [Correspondance des identifiants](../../results/scene_v5/mapping.csv) · [Quarantaine](../../data/processed/v5/quarantine.csv)

## Rapport de vérification des intersections

Le [rapport CSV](../../results/scene_v5/intersections.csv) contient 27 comparaisons deux à deux, chacune sur sept clés. Chacune des 189 valeurs est nulle.

|Périmètre comparé|Comparaisons|Intersections détectées|
|---|---:|---:|
|Six partitions actives, quarantaine incluse|15|0|
|Trois ensembles externes de plis, toutes variantes|3|0|
|Ajustement, calibration et évaluation dans chacun des trois plis|9|0|

Clés vérifiées séparément pour chaque comparaison : scene_id, old_scene, group_id, original_id, image_sha256, pixel_hash et sample_id. Les masques nuls sont partagés par construction. Leur empreinte ne constitue pas une clé d’indépendance. En validation croisée, un groupe évalué dans un pli peut servir à apprendre dans un autre, avec réinitialisation intégrale de chaque modèle.

Le [contrôle indépendant](../../results/scene_v5/verification.json) relit les fichiers écrits, vérifie 27 empreintes de fichiers, l’égalité avec le manifeste original hors nouvelles colonnes, les liens acceptés, les partitions, la couverture unique des 306 images BASE externes, les rôles, l’équilibre et la séparation des trois ensembles de calibration. Toutes les empreintes de 12 334 images et 1 917 masques distincts ont été recalculées sur disque avec succès. Zéro intersection mesurée ne garantit pas l’absence de toute ressemblance sémantique.

## Notebook et recette locale

La version antérieure à la restauration a été copiée dans `.venv-backup-phase1/v5_before_restore/05_SIFT_RANSAC.ipynb`. Son SHA-256 est `425a57bd96398915fe81e74a24db215ff0b9ba5bfe799635f4a3a04f50083fb8`. Le fichier de référence dans `.venv-backup-phase1/20261214-061350/notebooks/` a été vérifié contre results/environment/integrity_check.json avant copie.

Après restauration, le SHA-256 du notebook est `a778d3c33a6142cebf1a33e5a316cc595fee9bb8b26352034b0248b808bf83e8`. Les deux substitutions de métadonnées reproduisent la sauvegarde au niveau octet. Les cellules et sorties sont intactes. Le noyau historique copymove-ai peut nécessiter de sélectionner l’interpréteur local dans l’éditeur. Réenregistrer le notebook peut modifier à nouveau son empreinte. Le fichier diffère désormais de HEAD sur les deux noms de noyau. Le verrou et les tests existants sont inchangés.

|Commande depuis la racine avec .venv-gpu|Résultat du 19 décembre 2026|
|---|---|
|`python -B -m unittest discover -s tests -p test_data_v2.py -k test_lock`|1/1 en 0,144 s|
|`python -B -m unittest discover -s tests`|62/62 en 6,574 s, avec accès normal aux fichiers temporaires Windows|
|`python -B -m scripts.verify_scenes_v5`|Contrôles V5 sur disque réussis, distincts des 62 tests|

## Reproductibilité

Pour vérifier sans réécrire les manifestes, utiliser uniquement scripts.verify_scenes_v5. La reconstruction suit scripts.scene_scan_v5, la revue humaine consignée dans scripts/scene_links_v5.csv puis scripts.build_scenes_v5. Chaque module s’exécute depuis la racine avec python -B -m. Le [registre SHA-256](../../results/scene_v5/sha256.json) protège les artefacts de cette génération. Les manifestes locaux sous data/processed/v5 restent ignorés par Git comme le reste de data/processed. Les planches de revue restent sous results/data_audit/private. Aucun changement de V4.


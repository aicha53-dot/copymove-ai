# Matrice de traçabilité — phase 2

État local au 14 décembre 2026. CV désigne Computer Vision, DAI le développement d’applications intelligentes, DOC les livrables documentaires, SCI les contrôles scientifiques et QA l’assurance qualité. Priorités proposées pour la finalisation. VALIDÉ porte sur le critère indiqué dans le périmètre observé. Les preuves HTTP et les limites sont détaillées dans [l’audit](PHASE_00_AUDIT.md). Les numéros de notebooks renvoient au dossier notebooks/.

|ID|Module|Exigence|Priorité|Statut|Preuve réelle|Écart constaté|Action corrective|Critère de validation|
|---|---|---|---|---|---|---|---|---|
|CV01|CV|Détection et classification binaire|Haute|VALIDÉ|POST compare 001_F et 001_O|Deux alertes sur l’original|Suivre les FP|Décision binaire pour chaque image|
|CV02|CV|Localisation|Haute|PARTIEL|results/final_metrics.csv|Dice interne 0,059 et externe absent|Valider annotations et évaluer|Masques alignés et scores par corpus compatible|
|CV03|CV|Justifier les approches|Haute|PARTIEL|PREPROCESSING_PIPELINE.md et notebook 05|Comparaison des nouveaux traitements non réalisée|Évaluer sur développement|Compromis documentés sur validation|
|CV04|CV|Entraîner et évaluer|Haute|PARTIEL|results/history_rgb.csv et final_metrics.csv|Seul le modèle historique a été entraîné|Comparer A et B ultérieurement|Résultats reproductibles et poids identifiés|
|CV05|CV|Métriques image|Haute|VALIDÉ|results/comparison_unet_sift.csv|Spécificité non affichée dans ce CSV|Joindre matrices|F1 retrouvé depuis prédictions|
|CV06|CV|Métriques pixel|Haute|PARTIEL|results/data_audit/coverage_pairs.csv et MASK_CONVENTIONS.md|Scores externes absents|Calculer après gel|Dice et IoU sur 91 positifs externes|
|CV07|CV|Prétraitement justifié|Haute|VALIDÉ|notebooks/02_Preprocessing.ipynb|Petites régions sensibles|Contrôler la réduction|Ratio préservé et cibles binaires|
|CV08|CV|Textures uniformes|Haute|PARTIEL|results/eda/hard_cases.csv C008|Texture locale décrite sans nouvelle prédiction|Mesurer les erreurs par strate|FP FN IoU détaillés|
|CV09|CV|Petits objets|Haute|PARTIEL|results/eda/regions_stats.csv et arc20024|Petites unions identifiées|Distinguer objets et union|Rappel et IoU par taille|
|CV10|CV|Ambiguïté sémantique|Haute|PARTIEL|DATASET_COMPARISON.md et V001|Répétitions illustrées sans mesure dédiée|Annoter ambiguïtés et quantifier erreurs|Analyse critique illustrée et chiffrée|
|CV11|CV|Séparer classification et localisation|Haute|VALIDÉ|results/sift_error_analysis.csv|Catégories exclusives|Croiser les deux axes|FP FN et TP mal localisés distingués|
|CV12|CV|Sources et limites|Haute|VALIDÉ|docs/data_cards/ et DATA_ACQUISITION_GUIDE.md|Licence initiale CASIA non établie séparément|Limiter au cadre académique et confirmer les droits|Sources et restrictions documentées|
|CV13|CV|XAI|Recommandée|PARTIEL|app/analysis_v2.py explain_sift|Attribution U-Net non démontrée|Tester explications par occultation|Effet mesuré et exemples commentés|
|CV14|CV|Généralisation|Valorisée|PARTIEL|reserve.csv et external.csv|Réserve gelée sans résultats|Évaluer après gel|Comparaison indépendante publiée|
|DAI01|DAI|01 Comprendre le problème|Haute|VALIDÉ|docs/analyse_besoin.md A|Aucun relevé|Maintenir périmètre|Fraude intra-image explicitée|
|DAI02|DAI|02 Définir les objectifs|Haute|VALIDÉ|docs/analyse_besoin.md B|Cibles numériques absentes|Fixer objectifs avant essais|Classification et segmentation définies|
|DAI03|DAI|03 Identifier les données|Haute|VALIDÉ|docs/data_cards/UNIFIED_DATASET.md|Écarts de volumes tracés|Maintenir version|Trois inventaires réels|
|DAI04|DAI|04 Préparer et nettoyer|Haute|VALIDÉ|scripts/audit_v2.py et results/data_audit/exclusions.csv|Rejets conservateurs|Préserver le registre|Références admises ou motivées|
|DAI05|DAI|05 Choisir les méthodes|Haute|VALIDÉ|src/sift_detector.py et src/pipeline.py|Deux méthodes seulement|Garder comparaison|Choix classique et DL explicités|
|DAI06|DAI|06 Développer et entraîner|Haute|PARTIEL|experiment_B.csv et tests/test_data_v2.py|Données chargées sans apprentissage enrichi|Journaliser les futures expériences|Comparaison A et B|
|DAI07|DAI|07 Évaluer|Haute|PARTIEL|notebooks/04_Evaluation.ipynb|Analyse incomplète|Compléter strates|Résultats par tâche et limite|
|DAI08|DAI|08 Intégrer le modèle|Haute|VALIDÉ|POST compare HTTP 200 et app/analysis_v2.py|V2 locale|Préserver adaptateur|Deux rapports sur image seule|
|DAI09|DAI|09 Interface|Haute|PARTIEL|Brave V2 comparaison 001_F.png, results/audit/phase01_validation.json|Exports non téléchargés|Contrôler les fichiers exportés|Import affichage export vérifiés|
|DAI10|DAI|10 API|Haute|VALIDÉ|app/api.py et essais Uvicorn|Contrat V2 à consolider|Documenter exemples|Quatre GET et POST opérationnels|
|DAI11|DAI|11 Sécurité|Haute|PARTIEL|tests/test_api.py|Charge et exposition distante non validées|Tester limites et concurrence|Rejets attendus et ressources bornées|
|DAI12|DAI|12 Déploiement|Haute|VALIDÉ|scripts/setup_gpu.ps1 et REPRODUCIBILITY_GUIDE.md, Uvicorn vérifié dans Brave|Portée locale uniquement|Conserver le périmètre documenté|Installation propre et démarrage local avec les artefacts|
|DOC01|DOC|Contexte et problématique|Haute|VALIDÉ|docs/analyse_besoin.md A|Aucun relevé|Conserver|Contexte et entrée décrits|
|DOC02|DOC|Objectifs|Haute|VALIDÉ|docs/analyse_besoin.md B|Aucun relevé|Conserver|Sorties attendues décrites|
|DOC03|DOC|Utilisateurs|Haute|VALIDÉ|docs/analyse_besoin.md C|Aucun relevé|Conserver|Publics identifiés|
|DOC04|DOC|Besoins fonctionnels|Haute|VALIDÉ|docs/analyse_besoin.md D|Recette distincte|Relier aux tests|Parcours décrit|
|DOC05|DOC|Besoins non fonctionnels|Haute|PARTIEL|docs/analyse_besoin.md G|Budgets absents|Quantifier|Latence mémoire et confidentialité vérifiables|
|DOC06|DOC|Fonctionnalités intelligentes|Haute|VALIDÉ|docs/analyse_besoin.md E|Aucun relevé|Conserver|Score et masque expliqués|
|DOC07|DOC|Données nécessaires|Haute|VALIDÉ|docs/analyse_besoin.md F|Disponibilité distincte|Conserver|Classes annotations et provenance listées|
|DOC08|DOC|Critères d’évaluation|Haute|VALIDÉ|docs/analyse_besoin.md H|Seuils de réussite à définir|Préciser agrégation|Métriques image et pixel listées|
|DOC09|DOC|Caractéristiques des datasets|Haute|VALIDÉ|docs/data_cards/|Différences de format documentées|Suivre la provenance|Volumes annoncés et locaux distincts|
|DOC10|DOC|Analyse complète des données|Haute|VALIDÉ|notebooks/06_EDA_V2.ipynb et results/eda|Réserve volontairement isolée|Conserver cette isolation|Statistiques et figures des trois corpus|
|DOC11|DOC|Pipeline de prétraitement|Haute|VALIDÉ|src/dataset_v2.py et PREPROCESSING_PIPELINE.md|Aucun filtre final sélectionné|Comparer sur validation|Géométrie et conventions testées|
|DOC12|DOC|Pipeline global|Haute|PARTIEL|docs/application_web.md|V2 séparée|Unifier parcours|Flux des deux modèles documenté|
|DOC13|DOC|Architecture|Haute|PARTIEL|docs/architecture.md|Conception antérieure|Actualiser|Schéma conforme au code|
|DOC14|DOC|Rôle et types des API|Haute|PARTIEL|docs/application_web.md et app/api.py|Contrats répartis|Consolider routes|Entrées sorties erreurs et types documentés|
|DOC15|DOC|Sauvegarde du prétraitement|Haute|VALIDÉ|configs/data_v2.json et src/dataset_v2.py|Poids traités séparément|Conserver code et configuration|Fusion déterministe et prétraitement testé|
|DOC16|DOC|Sauvegarde de l’apprentissage|Haute|PARTIEL|models/pipeline_config.json|Poids hors Git|Prévoir stockage contrôlé|Restauration avec empreinte vérifiée|
|DOC17|DOC|Justification de l’intégration|Haute|PARTIEL|docs/application_v2.md|Choix par défaut à étayer|Comparer coûts et erreurs|Décision motivée sans test externe|
|DOC18|DOC|Étapes d’apprentissage|Haute|VALIDÉ|notebooks/03_Training.ipynb|Pas de nouvel essai|Conserver|Optimiseur arrêt et sélection décrits|
|DOC19|DOC|Couches applicatives|Haute|PARTIEL|docs/architecture.md|Adaptateurs V2 à aligner|Cartographier modules|Dépendances et responsabilités explicites|
|DOC20|DOC|Interprétation utilisateur|Haute|PARTIEL|app/analysis_v2.py avertissement|Compréhension non vérifiée|Illustrer erreurs|Score non calibré et limites compris|
|DOC21|DOC|Structure du projet|Haute|VALIDÉ|README.md section Organisation|Aucun relevé|Maintenir la carte|Rôles et fichiers locaux identifiés|
|DOC22|DOC|Nom personnalisé|Haute|VALIDÉ|README.md|Aucun relevé|Maintenir|CopyMove Forensic AI affiché|
|SCI01|SCI|CoMoFoD principal et deux classes|Critique|VALIDÉ|data/processed/manifest.csv|C099 écarté|Maintenir groupes|Deux classes dans chaque partition active|
|SCI02|SCI|COVERAGE réservé au test|Critique|VALIDÉ|notebooks 03 à 05 et manifeste|Historique manuel inconnu|Geler protocole|Zéro ligne externe dans train ou validation|
|SCI03|SCI|CASIA CMFD obligatoire|Critique|VALIDÉ|experiment_B.csv et test_batches|Entraînement hors phase|Conserver les lots réels|Deux classes CASIA dans B et chargement PyTorch|
|SCI04|SCI|Absence de splicing CASIA|Critique|VALIDÉ|scripts/casia_v2.py pairs et casia_pairs.csv|Dépend de la qualité des annotations auteurs|Refuser toute ambiguïté|Sélection par liste positive et parent unique sans Tp_D|
|SCI05|SCI|Fuites et groupement|Critique|VALIDÉ|results/data_audit/duplicates.csv et cross_partition_candidates.csv|Recadrages non exhaustifs|Conserver les groupes|Zéro intersection mesurée|
|SCI06|SCI|Dimensions et conventions|Critique|VALIDÉ|scripts/verify_data_v2.py et MASK_CONVENTIONS.md|Pas de direction CoMoFoD|Évaluer sur union|Forme et binarité des masques admis contrôlées|
|SCI07|SCI|Augmentation train seul|Critique|VALIDÉ|tests/test_data_v2.py test_train_only et test_synchronization|Aucun relevé|Préserver la garde|Augmentation train seul et synchronisée|
|SCI08|SCI|Seuils sur développement|Critique|VALIDÉ|notebooks 03 et 05, results/sift_validation.csv|Pas de journal immuable|Archiver choix|Sélection sur validation seule dans le code|
|SCI09|SCI|Prétraitement train et inférence|Critique|VALIDÉ|src/pipeline.py ImageDataset et predict_map|Parité numérique complète non testée|Ajouter test|Même fonction taille et mode|
|SCI10|SCI|Image seule sans référence|Critique|VALIDÉ|POST compare 001_F et 001_O|Aucun relevé|Conserver test|Un fichier par requête|
|QA01|QA|Reproductibilité|Critique|VALIDÉ|results/environment/phase01_after.json et scripts/setup_cpu.ps1 et setup_gpu.ps1|Portée Windows 3.13|Rejouer les contrôles à chaque modification|Deux installations propres et tests verts|
|QA02|QA|Rapport final et captures|Haute|MANQUANT|docs/etude_datasets.pdf limité au cadrage|Dossier final absent|Assembler preuves|Rapport et captures de recette|
|QA03|QA|Concordance exacte au PDF professeur|Haute|VALIDÉ|Projets CV.pdf p. 7 et Cahier de charge dev app inte.pdf p. 1 à 3, références locales dans PHASE_01_STABILIZATION.md|Suffixes de téléchargement différents|Conserver la traçabilité|Clauses du sujet 13 et livrables rapprochés|

Les lignes CV01 à CV14 couvrent le sujet 13 de la page 7, avec prétraitement requis et XAI recommandée. Les lignes DAI01 à DAI12 correspondent à la page 1 du cahier. DOC01 à DOC22 couvrent ses pages 2 et 3. La généralisation et l’obligation des trois corpus sont suivies en complément. QA03 confirme la lecture et le rapprochement documentaire, sans présumer que tous les livrables sont terminés.

Révision du 14 décembre 2026 après lecture du sujet 13, page 7, et du cahier des charges, pages 1 à 3. Les chemins de CSV V2 sont relatifs à data/processed/v2 ou results/data_audit. CV04 passe à PARTIEL pour le périmètre élargi. La phase 2 valide les données, sans valider les résultats futurs.

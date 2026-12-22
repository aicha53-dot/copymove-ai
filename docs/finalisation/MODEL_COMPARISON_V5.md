# Comparaison V5 — SIFT + RANSAC, U-Net et Similarity U-Net

CopyMove Forensic AI · EMSI · Aicha EL BEKALI et Malak ACHARI · 19 décembre 2026

**Décision — aucun remplacement du modèle principal.** La référence SIFT localise mieux les copies dans cette série, avec un taux de fausses alertes supérieur à l’objectif. M4 améliore l’accuracy équilibrée par rapport à M2, mais ne remplit ni le critère de calibration ni le critère de gain en localisation.

## 1. Ce que mesure la comparaison

Les trois méthodes ont traité les mêmes 153 paires authentique–falsifiée, réparties sur 19 composantes CoMoFoD. Les 918 prédictions couvrent une fois chaque image par méthode. L’évaluation des réseaux a commencé après le [gel des six checkpoints](../../results/training_v5/frozen.json). Les données du pli externe n’ont servi ni à l’arrêt ni aux seuils. Les résultats des réseaux correspondent au point de repli diagnostique 0,50 / 0,50 sur les trois plis. Aucun couple de seuils admissible en calibration. Voir [rapport d’entraînement](TRAINING_V5_REPORT.md).

**Référence historique.** Configuration SIFT vérifiée contre V4, sans recalibration. Côté maximal 512, 1 800 points demandés, distance minimale 18 px, ratio 0,90, reprojection affine RANSAC 3 px, graine 42, décision à huit correspondances cohérentes. Le masque repose sur les supports locaux et une fermeture morphologique. Aucun seuil pixel neuronal ne s’applique. Le score est un compte de paires.

**Limite d’indépendance.** Le rapprochement avec results/sift_validation_predictions.csv retrouve 32 des 306 images dans la validation historique de SIFT. Leurs quatre composantes V5 représentent 74 images au total. SIFT est une référence historique figée, avec exposition antérieure partielle. Les trois méthodes partagent les exemples de mesure mais leur historique de sélection diffère. Les 19 composantes sont issues du développement. Cette comparaison ne vaut pas une validation indépendante sur un nouveau corpus.

## 2. Résultat principal, même poids pour chaque composante

Calculer chaque métrique dans chaque groupe, puis moyenner les 19 résultats. Un lieu à 17 paires reçoit le même poids qu’un lieu à deux paires. Les classes sont équilibrées dans chaque groupe, donc accuracy et accuracy équilibrée (BA) coïncident. La précision et le F1 sont calculés avant la moyenne et valent zéro si leur dénominateur est nul. Le Dice et l’IoU bruts sont moyennés sur les falsifications, y compris celles dont la décision est négative.

|Méthode|Accuracy = BA|Précision|Rappel|F1|FPR|Dice|IoU|
|---|---:|---:|---:|---:|---:|---:|---:|
|SIFT + RANSAC|74,73 %|77,46 %|88,24 %|79,38 %|38,77 %|0,339|0,242|
|M2-V5|46,80 %|44,33 %|78,91 %|55,66 %|85,30 %|0,079|0,048|
|M4-V5|52,75 %|46,68 %|75,58 %|56,01 %|70,08 %|0,074|0,042|

SIFT dépasse les objectifs de BA (60 %) et rappel (50 %), mais son FPR dépasse le plafond de 25 % de 13,77 points. Les deux réseaux dépassent le rappel minimal tout en échouant sur la BA et le FPR. Leur score de localisation reste faible même si l’on montre le masque pour toutes les images. Si l’interface masquait les localisations après une décision négative, les Dice deviendraient respectivement 0,337, 0,070 et 0,065.

## 3. Résultats par pli

Moyennes par composante dans chaque pli, sauf AUC ROC calculée sur les scores individuels du pli et temps moyen par image. Les AUC des réseaux sont séparées par pli pour éviter de comparer directement des scores venant de poids différents.

|Méthode|Pli|Acc. = BA|Précision|Rappel|F1|FPR|AUC|Dice|IoU|ms|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|SIFT|1|0,806|0,857|0,817|0,812|0,204|0,749|0,287|0,211|111,26|
|SIFT|2|0,681|0,694|0,931|0,766|0,569|0,680|0,289|0,196|73,94|
|SIFT|3|0,745|0,758|0,911|0,800|0,420|0,865|0,450|0,325|100,94|
|M2|1|0,449|0,389|0,755|0,512|0,857|0,419|0,085|0,049|11,48|
|M2|2|0,458|0,450|0,757|0,546|0,840|0,564|0,057|0,034|14,03|
|M2|3|0,500|0,500|0,861|0,619|0,861|0,578|0,093|0,062|14,10|
|M4|1|0,488|0,379|0,630|0,469|0,654|0,495|0,060|0,034|16,57|
|M4|2|0,500|0,500|0,896|0,627|0,896|0,588|0,089|0,051|22,60|
|M4|3|0,601|0,536|0,763|0,600|0,561|0,562|0,077|0,043|22,47|

![Comparaison par pli](v5/plis.png)

### Moyenne et écart-type des trois plis

Chaque pli a ici le même poids. La synthèse principale donne le même poids aux 19 composantes, d’où les légères différences. Les écarts-types sont calculés avec le diviseur 3 − 1.

|Méthode|BA|Rappel|FPR|AUC ROC|Dice|IoU|
|---|---|---|---|---|---|---|
|SIFT|0,744 ± 0,063|0,886 ± 0,061|0,398 ± 0,184|0,765 ± 0,093|0,342 ± 0,094|0,244 ± 0,071|
|M2|0,469 ± 0,027|0,791 ± 0,061|0,853 ± 0,011|0,521 ± 0,088|0,079 ± 0,019|0,048 ± 0,014|
|M4|0,530 ± 0,062|0,763 ± 0,133|0,703 ± 0,173|0,548 ± 0,048|0,075 ± 0,014|0,043 ± 0,008|

[Statistiques complètes par pli](../../results/training_v5/summary/fold_macro_mean_sd.csv) · [Mesures par composante](../../results/training_v5/summary/scenes.csv)

## 4. Incertitude et décision M4 contre M2

Intervalles descriptifs à 95 % obtenus avec 10 000 tirages avec remise de 19 composantes, graine 42. Les mêmes indices sont utilisés pour toutes les méthodes afin de préserver l’appariement. Les bornes sont les quantiles 2,5 et 97,5 %. Ces intervalles ne couvrent pas la variabilité entre graines d’apprentissage, ni toute la dépendance entre modèles entraînés sur des plis qui se recouvrent.

|Méthode|BA|FPR|Dice|
|---|---|---|---|
|SIFT|[0,656 ; 0,842]|[0,193 ; 0,589]|[0,247 ; 0,431]|
|M2|[0,417 ; 0,500]|[0,715 ; 0,967]|[0,040 ; 0,124]|
|M4|[0,475 ; 0,584]|[0,520 ; 0,858]|[0,043 ; 0,113]|
|Écart apparié M4 − M2|[+0,018 ; +0,112]|[−0,339 ; +0,023]|[−0,041 ; +0,039]|

* La BA augmente de 5,94 points avec M4. Le FPR diminue de 15,22 points en moyenne, avec un intervalle qui contient zéro. Le rappel diminue de 3,33 points.
* L’écart de Dice vaut **−0,0045** pour un gain requis de +0,03. Par pli, les différences sont −0,0249, +0,0314 et −0,0165. Un seul pli présente un gain, contre deux requis. L’intervalle apparié contient zéro.
* Aucun des deux réseaux n’est admissible en calibration. L’avantage de BA observé ne justifie pas la promotion de M4. Les résultats ne démontrent pas non plus une supériorité générale de M2 en segmentation.

[Intervalles et écarts-types par scène](../../results/training_v5/summary/macro_intervals.csv)

## 5. Lecture complémentaire sur les 306 images

Ici chaque fichier pèse autant. Les 153 authentiques et 153 falsifications contiennent des vues apparentées. Les matrices indiquent les effectifs réels, pas des nombres de scènes indépendantes.

|Méthode|VN / FP / FN / VP|Acc. = BA|Précision|Rappel|F1|FPR|Dice|IoU|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|SIFT|100 / 53 / 18 / 135|0,768|0,718|0,882|0,792|0,346|0,337|0,241|
|M2|18 / 135 / 29 / 124|0,464|0,479|0,810|0,602|0,882|0,080|0,049|
|M4|31 / 122 / 23 / 130|0,526|0,516|0,850|0,642|0,797|0,084|0,048|

![Matrices de confusion](v5/confusion.png)

La pondération change même le signe du petit écart de Dice entre M4 et M2. La conclusion suit le critère par scène annoncé avant les mesures. Parmi les exemples SIFT, C003 donne huit fausses alertes sur huit authentiques et un Dice moyen d’environ 0,003. C002 ne donne aucune fausse alerte et atteint 0,715 de Dice. Les motifs répétés sont une explication plausible pour certaines erreurs. Le contraste entre ces groupes montre que la moyenne seule masque les différences entre lieux.

### Temps par image

|Méthode|Moyenne|Médiane|95e percentile|
|---|---:|---:|---:|
|SIFT, CPU OpenCV|95,80 ms|107,68 ms|123,52 ms|
|M2, GPU|13,19 ms|13,87 ms|15,11 ms|
|M4, GPU|20,51 ms|22,32 ms|23,88 ms|

Mesure séquentielle après préchauffage, sur image RGB déjà décodée, avec prétraitement, transfert et retour du masque inclus. Synchronisation GPU, quatre threads OpenCV. Un seul passage dans l’ordre SIFT, M2, M4. Les temps dépendent de la machine et de l’ordre des calculs. Ils ne couvrent ni le chargement initial des poids, ni FastAPI, ni l’interface.

## 6. À expliquer en soutenance

**Pourquoi un bon rappel ne suffit-il pas ?** M4 signale 130 des 153 falsifications et accuse aussi 122 des 153 images intactes. Une alerte fréquente retrouve beaucoup de copies mais aide peu à trier les images.

**Que change la similarité ?** M4 compare des régions éloignées dans les cartes de caractéristiques. Deux fenêtres semblables peuvent créer une forte réponse. Le mécanisme mesure une ressemblance, sans garantir qu’une copie a été réalisée. Dans cette série, il n’améliore pas de façon régulière le recouvrement du masque.

**Pourquoi séparer décision et masque ?** Le score image répond à « faut-il alerter ? ». Le Dice répond à « les pixels indiqués couvrent-ils la zone annotée ? ». Une image peut être signalée pour la mauvaise région. Les sorties ont été évaluées séparément.

**Pourquoi conserver une méthode classique ?** La cohérence géométrique donne ici de meilleurs résultats de localisation. Elle reste sensible aux répétitions et sa configuration historique a déjà rencontré certains exemples. On la présente comme aide à l’examen, sans certifier l’authenticité.

## 7. Traçabilité

[Prédictions individuelles](../../results/training_v5/summary/predictions.csv) · [Résultats par image et par pli](../../results/training_v5/summary/fold_images.csv) · [Synthèse image](../../results/training_v5/summary/images.csv) · [Synthèse scène](../../results/training_v5/summary/macro.csv) · [Empreintes du passage externe](../../results/training_v5/evaluation/complete.json) · [Évaluateur](../../scripts/evaluate_v5.py) · [Calcul des tableaux](../../scripts/report_v5.py)

L’évaluation externe a duré 42,9 s, préchauffage compris. Les identifiants, labels, décisions et comptes de pixels ont été revérifiés après écriture. Aucune mesure externe n’a servi à changer les seuils, les poids ou les paramètres. Fin de la première série.


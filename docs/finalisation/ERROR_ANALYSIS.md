# CopyMove Forensic AI — Analyse scientifique des erreurs

Aicha EL BEKALI et Malak ACHARI · EMSI · 19 décembre 2026 · Phase 1

**Décision proposée — valider d’abord les groupes de scènes.** Les empreintes exactes de la phase 0 ne repéraient pas les changements de cadrage. L’examen géométrique et visuel retrouve plusieurs lieux communs aux partitions. Cela limite la portée des performances historiques. Aucune expérience du plan final n’a été lancée.

## 1. Périmètre et preuves

Les modèles nominaux sont M0 (U-Net RGB historique), M1 (SIFT + RANSAC), M2/M4 (U-Net sans/avec similarité sur A) et M3/M5 (mêmes familles sur B, avec CASIA). Les quatre contrôles JPEG85 sont exclus de cette analyse M0–M5. Toutes les décisions archivées ont été conservées. Aucun seuil n’a été recherché.

|Rôle|Jeu, négatifs + positifs|Figure par modèle|
|---|---|---|
|Développement déjà utilisé pour sélectionner les modèles|CoMoFoD validation, 18 + 18|[Validation](phase1/val.png)|
|Description historique uniquement|CoMoFoD interne, 24 + 24|[Interne](phase1/test.png)|
|Dégradations des mêmes images internes|CoMoFoD robustesse, 576 + 576|[Robustesse](phase1/robustness.png)|
|Évaluation externe déjà consultée|COVERAGE, 91 + 91|[Externe](phase1/external.png)|
|Réserve déjà évaluée|CASIA, 142 + 184|[CASIA](phase1/reserve.png)|

Chaque planche contient six matrices, six histogrammes, six ROC et six courbes précision-rappel. Lignes des matrices = vérité, colonnes = décision, 0 = authentique, 1 = falsifiée. Les histogrammes donnent les effectifs, avec le seuil historique en pointillé. M1 utilise un axe logarithmique avec zone linéaire près de zéro pour les nombres de correspondances. Les scores neuronaux ne sont pas calibrés. Les courbes décrivent le classement sur tous les scores, sans sélectionner de point de fonctionnement. AP désigne la précision moyenne pondérée par les incréments de rappel. Sa référence aléatoire dépend de la prévalence, notamment 56,4 % sur CASIA.

**Contrôles.** Sur 10 464 lignes modèle × image, les identifiants, labels et partitions concordent avec le manifeste. Les décisions sont reproductibles avec les seuils gelés et les Dice positifs avec les comptes de pixels. Les 24 synthèses hors validation concordent avec V4 pour les matrices, accuracy, précision, rappel, F1, FPR, accuracy équilibrée, AUC ROC, AP, Dice et IoU. Les [4 883 erreurs de classification](phase1/errors.csv) incluent les répétitions entre modèles et variantes. Ce nombre ne mesure pas un taux de généralisation.

## 2. Validation — ce que la sélection historique a vu

![Diagnostics de validation](phase1/val.png)

|Modèle|Médianes auth. / fals.|AUC / AP|Précision|Rappel|F1|FPR|Acc. équilibrée|Dice / IoU|
|---|---|---|---:|---:|---:|---:|---:|---|
|M0|0,918 / 0,918|0,580 / 0,652|0,586|0,944|0,723|0,667|0,639|0,240 / 0,179|
|M1|17,5 / 21,5|0,549 / 0,554|0,567|0,944|0,708|0,722|0,611|0,261 / 0,216|
|M2|0,913 / 0,909|0,531 / 0,600|0,556|0,833|0,667|0,667|0,583|0,294 / 0,220|
|M3|0,599 / 0,602|0,602 / 0,647|0,625|0,556|0,588|0,333|0,611|0,238 / 0,150|
|M4|0,745 / 0,747|0,627 / 0,620|0,581|1,000|0,735|0,722|0,639|0,251 / 0,172|
|M5|0,640 / 0,656|0,657 / 0,719|0,600|0,667|0,632|0,444|0,611|0,167 / 0,110|

Les quartiles centraux de M4 se chevauchent largement (0,279–0,845 contre 0,577–0,875). M3 concentre également les scores autour de 0,60. M0 et M2 donnent des scores élevés aux deux classes. M5 classe mieux les exemples de cette petite validation selon l’AUC, avec une localisation médiocre. M1 présente des effectifs très dispersés, avec des intervalles interquartiles 2,25–31,25 et 18–31,25. Les médianes ne suffisent pas à séparer les classes.

**Classification.** FPR = FP/(FP+VN), spécificité = 1−FPR et accuracy équilibrée = (rappel + spécificité)/2. Ici les deux classes ont le même effectif. M4 accepte les 18 falsifications mais accuse 13 authentiques. Comme le F1 ignore les vrais négatifs, il atteint 0,735 malgré ces fausses alertes.

**Segmentation.** Pour les pixels, Dice = 2VP/(2VP+FP+FN) et IoU = VP/(VP+FP+FN). Les moyennes portent sur les images falsifiées, même si la décision est négative. Pour mesurer la perte si le masque est caché après une décision négative, on moyenne aussi Dice × décision. Pour M3, on passe de 0,238 à 0,116. Pour M2, de 0,294 à 0,272. Une meilleure décision globale peut donc changer la localisation visible sans modifier un seul pixel du réseau.

## 3. Tests historiques — portée des résultats

![Diagnostics internes](phase1/test.png)

|Interne|Médianes auth. / fals.|FP / FN|Acc. équilibrée|AUC / AP|Précision / rappel pixel|Dice / IoU|
|---|---|---|---:|---|---|---|
|M0|0,229 / 0,275|1 / 20|0,563|0,549 / 0,578|0,339 / 0,034|0,059 / 0,032|
|M1|9 / 10|15 / 9|0,500|0,571 / 0,659|0,261 / 0,178|0,192 / 0,144|
|M2|0,715 / 0,694|23 / 1|0,500|0,497 / 0,490|0,204 / 0,062|0,074 / 0,044|
|M3|0,595 / 0,605|8 / 9|0,646|0,554 / 0,576|0,091 / 0,007|0,012 / 0,007|
|M4|0,628 / 0,638|24 / 0|0,500|0,601 / 0,686|0,191 / 0,020|0,025 / 0,015|
|M5|0,611 / 0,593|6 / 18|0,500|0,389 / 0,434|0,214 / 0,019|0,025 / 0,014|

M0 change fortement de distribution entre validation et interne. M2 et M4 alertent presque toujours. Pour M4, même le score interne minimal de 0,415 dépasse 0,20. Une modification du seuil image ne peut restaurer les pixels manqués. M3 retrouve en moyenne 0,7 % des pixels positifs malgré 15 décisions positives correctes. M5 inverse l’ordre des médianes sur ces sept scènes. Cela ne justifie aucune inversion de labels.

|Jeu|M0|M1|M2|M3|M4|M5|
|---|---|---|---|---|---|---|
|Robustesse, acc. équilibrée / Dice|0,532 / 0,056|0,505 / 0,183|0,505 / 0,080|0,617 / 0,012|0,500 / 0,025|0,485 / 0,022|
|COVERAGE|0,505 / 0,072|0,571 / 0,431|0,511 / 0,104|0,511 / 0,036|0,500 / 0,084|0,473 / 0,071|
|CASIA|0,493 / 0,013|0,842 / 0,501|0,500 / 0,025|0,522 / 0,013|0,501 / 0,018|0,505 / 0,025|

M1 passe de médianes 28 / 71 sur COVERAGE à 0 / 25 sur CASIA, avec FPR respectifs de 0,758 et 0,190. L’architecture des scènes, la taille des régions et le format diffèrent simultanément. Aucune attribution causale au JPEG n’est possible. M4 conserve un FPR de 1 sur COVERAGE et 0,993 sur CASIA. Aucun remplacement de modèle ne découle de ces observations.

## 4. Où les erreurs se concentrent

![Strates de taille, contraste, transformation et dégradation](phase1/strates.png)

[Table détaillée par modèle et par niveau](phase1/strata.csv). Les classes de taille reprennent V4. Les bandes de contraste servent à la description uniquement. Les strates concernent les falsifications, les négatifs n’ont aucune région annotée.

* **Taille.** Sur CASIA, le Dice M1 augmente de 0,290 (≤2 %, 27 cas) à 0,421 (2–5 %, 45) puis 0,585 (>5 %, 112). En interne les valeurs sont 0,071, 0,049 et 0,519 sur 6, 11 et 7 cas. En validation les 14 petites régions obtiennent au contraire 0,297 contre 0,137 sur les quatre moyennes. Les scènes et les tailles se confondent. Une seule petite région sur COVERAGE rend sa moyenne particulièrement instable. Une réduction peut effacer les détails fins et les disques SIFT peuvent déborder d’une petite cible.
* **Uniformité.** region_texture est l’écart type des niveaux de gris dans l’union des zones. Les bandes low, mid et high correspondent à ≤20, ]20,40] et >40 sur 255. Un faible contraste peut limiter les extrema SIFT. Sur COVERAGE, Dice M1 de 0,085, 0,343 et 0,508 pour 3, 35 et 53 cas. M4 donne 0,000, 0,090 et 0,086. L’unique cas interne peu contrasté déclenche M1 et M4 sans recouvrement utile. Cet indicateur ne mesure ni la périodicité ni directement la densité de contours.
* **Géométrie.** En interne M1 détecte 5/6 translations, 3/5 rotations, 3/4 changements d’échelle, 4/5 combinaisons et 0/4 distorsions. Les quatre distorsions appartiennent à une seule scène. Sur COVERAGE, Dice M1 de 0,630 en translation, 0,460 en rotation et 0,241 en changement d’échelle. Les descripteurs tolèrent certaines transformations, mais une seule affine et des disques locaux ne garantissent pas la reconstruction de la région.
* **Concentration des erreurs.** Les neuf faux négatifs internes M1 proviennent tous de C017. Les six autres scènes produisent les quinze faux positifs. Sur C171, malgré une décision positive correcte sur la falsification, le Dice vaut environ 0,00084. Une image positive peut contenir des correspondances sans rapport avec la copie annotée.

### Dégradations appariées

Chaque niveau est comparé aux 24 paires de base de mêmes groupes et labels. Les valeurs suivantes sont des variations absolues moyennes M1, en points de proportion. Les 24 variantes ne créent aucune scène supplémentaire.

|Famille|Δ rappel|Δ FPR|Δ Dice|
|---|---:|---:|---:|
|BC luminosité|−0,014|−0,042|+0,006|
|CA contraste|−0,014|−0,042|−0,007|
|CR réduction des couleurs|−0,028|−0,014|+0,001|
|IB flou|−0,028|−0,111|−0,009|
|JC compression JPEG|−0,060|−0,046|−0,009|
|NA bruit ajouté|−0,083|−0,083|−0,038|

Le bruit perturbe les gradients locaux, le flou atténue les hautes fréquences et JPEG quantifie les coefficients. Ces mécanismes sont plausibles. La baisse simultanée du rappel et du FPR indique une perte d’alertes. Le Dice M1 vaut 0,113 sur NA1, 0,160 sur NA2 et 0,187 sur NA3. Le code NA a été récupéré à partir de variant pour éviter sa conversion en valeur manquante. M4 reste positif partout sous ces dégradations. Sa stabilité au niveau image ne démontre aucune robustesse.

## 5. SIFT — répétitions et ambiguïté géométrique

![Diagnostic des consensus SIFT](phase1/sift.png)

Les [399 alertes M1](phase1/sift.csv) hors variantes dégradées ont été rejouées avec le détecteur existant. Tous les nombres de correspondances acceptées reproduisent les scores archivés. Le diagnostic retire ensuite les paires du premier consensus et relance la même procédure sur les paires restantes. Un deuxième consensus d’au moins huit paires indique un autre support géométrique possible. Il peut correspondre à la même transformation. Il ne prouve pas l’existence de deux copies.

|Partition|FP avec second consensus|VP avec second consensus|FP sous 8 paires de positions uniques|
|---|---:|---:|---:|
|Validation|9/13|13/17|4/13|
|Interne|13/15|11/15|0/15|
|COVERAGE|46/69|45/82|6/69|
|CASIA|12/27|32/161|9/27|

**Inspection visuelle locale.** Les 13 FP de validation et 15 FP internes ont été examinés avec les segments acceptés. Les cinq scènes de validation concernées montrent toitures, fenêtres, façades ou parking. Les six scènes internes montrent notamment arcades, corniches, tuiles, cheminées et balcons. Les répétitions sont manifestes, particulièrement C007 et C109 sur les toits et C010 sur les arcades. Sur C032, quatre alertes proviennent de la même vue. Neuf paires acceptées se réduisent à sept couples de coordonnées arrondies au centième de pixel, avec un support presque linéaire (rapport des valeurs singulières 0,073). Les orientations multiples d’un même point sont une explication possible.

**Conclusion.** Répétitions visibles et ambiguïté géométrique coexistent. La présence d’un deuxième consensus est majoritaire parmi les FP internes et aussi parmi les VP. La rejeter systématiquement éliminerait 13 des 17 VP de validation. L’inspection qualitative n’est pas une annotation indépendante en aveugle et ne permet pas de répartir les causes en pourcentages exclusifs. Les images sources restent dans les diagnostics locaux ignorés par Git.

## 6. Apprentissage et déséquilibre des pixels

![Pertes et Dice de validation](phase1/loss.png)

|Réseau|Perte train initiale → finale|Meilleure époque historique|Lecture|
|---|---|---|---|
|M0|1,421 → 0,654|11 au minimum de perte validation|Validation 1,328 → 0,982 au minimum puis 1,023 à l’époque 16. Écart croissant compatible avec un surapprentissage tardif.|
|M2|1,776 → 0,567|5 selon J|Dice 0,294 à 5 puis 0,234 à 8.|
|M3|1,729 → 1,237|7 selon J|Dice 0,109 à 1, 0,238 à 7 puis 0,223. Progression tardive, budget éventuellement court.|
|M4|1,769 → 0,545|4 selon J|Dice 0,251 à 4 puis 0,182. Le gain train ne se retrouve pas en validation.|
|M5|1,730 → 1,165|5 selon J|Dice 0,167 à 5 puis 0,153. Oscillations importantes.|

J = 0,5(F1 + Dice) − 0,2(FPR + surface prédite sur authentiques). M1 ne s’entraîne pas. Pour M2–M5, les historiques ne contiennent pas de perte validation comparable et les seuils changent par époque. On ne peut conclure formellement à un sous-apprentissage de M3 ni à un surapprentissage des autres. Les données enrichies changent également la difficulté.

Dans A, B et la validation, les proportions natives de fond sont respectivement 97,17 %, 96,61 % et 99,03 %. La BCE moyenne peut donc favoriser le fond même avec des classes image équilibrées. Le Dice ajouté aux positifs rééquilibre le recouvrement. Il ne garantit pas la séparation des scores image. Les pilotes RGB historiques donnent des Dice de 0,077 pour BCE, 0,119 pour BCE + Dice et 0,060 pour la variante pondérée + Dice. Aucune justification actuelle pour ajouter une perte plus complexe.

## 7. Les six scènes et le risque de fuite

La validation comporte seulement sept originaux distincts par empreinte pixel, regroupés en six scènes. Les 18 paires se répartissent entre C007 (1), C023 (2), C025 (4), C031 (5), C032 (4), C109 (2). Trois scènes représentent 13/18 des paires. Les cinq vrais négatifs de M4 proviennent tous de C031. Ses Dice par scène vont de 0 à 0,637. [Moyenner d’abord par scène](phase1/scenes.csv) fait passer son Dice de 0,251 à 0,182 et son FPR de 0,722 à 0,833. Pour M1, le Dice passe de 0,261 à 0,185. Aucun intervalle précis de généralisation n’est défendable avec ces seuls groupes.

### Rectification de la portée de l’audit initial

Aucun recouvrement exact des identifiants ou empreintes n’avait été trouvé. Un contrôle complémentaire compare les 40, 7 et 10 originaux distincts de train, validation et test entre partitions (750 couples possibles). SIFT inter-images, 800 points maximum, ratio 0,70, homographie RANSAC à 3 px. Ces réglages servent exclusivement à rechercher des recadrages entre fichiers. Ils n’interviennent jamais dans M1. [Candidats avec au moins quatre inliers](phase1/overlap.csv). Les petits consensus peuvent être fortuits.

|Paires inspectées|Partitions|Inliers / paires|Observation visuelle|
|---|---|---:|---|
|C003 / C109|train / validation|476 / 497|Même maison, tuiles et fenêtres, cadrage différent|
|C026 / C032|train / validation|111 / 115|Parking et rangée de voitures communs|
|C002 / C031|train / validation|22 / 43|Même emplacement des deux motos sur la place|
|C017 / C018|test / train|185 / 189|Même rocaille photographiée à deux échelles|
|C001 / C010|train / test|26 / 31|Façade de la même gare|
|C023 / C035|validation / test|131 / 160|Même immeuble et balcons, zoom différent|

Le recouvrement de contexte est établi pour plusieurs lieux. On ignore son effet quantitatif sur les modèles et il ne prouve pas une mémorisation des masques. Les anciens résultats restent inchangés. Aucune image de test ne doit rejoindre le développement, même par regroupement.

### Protocole proposé pour une future expérience

1. Geler les partitions historiques, conserver les tests, la robustesse, COVERAGE et la réserve CASIA hors de tout réglage. Faire valider les liens de scènes sans consulter les performances. Mettre en quarantaine côté développement les composantes liées à un test. Ne déplacer aucun test dans un pli.
2. Sur le développement admissible uniquement, relier originaux, copies, variantes et quasi-doublons confirmés. Prendre les composantes connexes comme groupes indivisibles, contrôler empreintes, recadrages et absence d’intersection. Figer la liste et son empreinte avant les essais.
3. Prévoir trois plis externes groupés sur CoMoFoD si le nombre de lieux restants le permet. Équilibrer nombre de lieux, classes, tailles et transformations, sans fractionner les groupes. Viser au moins cinq lieux par pli. Si impossible, documenter la couverture et préférer une validation par lieu laissé de côté. Pour B, séparer aussi les scènes CASIA train et rapporter les résultats par domaine.
4. Dans chaque entraînement externe réserver des groupes internes pour arrêt et seuils. Ajuster uniquement sur ces groupes. Repartir de poids initialisés indépendamment du pli, car les checkpoints actuels ont déjà vu le train. Appliquer les augmentations après séparation. N’évaluer le pli externe qu’une fois le candidat figé.
5. Comparer référence et variante sur les mêmes groupes, graine et budget. Publier moyenne par lieu, dispersion entre plis, effectifs et écarts appariés. Les anciens tests restent descriptifs. Une véritable confirmation nécessitera des scènes inédites.

## 8. Intégrité du notebook SIFT

L’archive locale `.venv-backup-phase1/20261214-061350/notebooks/05_SIFT_RANSAC.ipynb` correspond exactement à l’empreinte de référence de `results/environment/integrity_check.json`. Le notebook courant correspond à HEAD (commit 60c32db) et à la sauvegarde locale `05_SIFT_RANSAC_20261214-181308.ipynb`.

|Champ JSON|Référence|Actuel|
|---|---|---|
|metadata.kernelspec.display_name, ligne 1337|Python (CopyMove AI)|Python (CopyMove Forensic AI)|
|metadata.kernelspec.name, ligne 1339|copymove-ai|copymove-forensic-ai|

Les deux substitutions en mémoire reproduisent exactement tous les octets du fichier courant. Les cellules, sorties, données de calcul et fins de ligne sont identiques. Empreinte de référence `a778d3c33a6142cebf1a33e5a316cc595fee9bb8b26352034b0248b808bf83e8`, courante `425a57bd96398915fe81e74a24db215ff0b9ba5bfe799635f4a3a04f50083fb8`.

L’inventaire a figé une variante locale du noyau déjà signalée dans PHASE_00_AUDIT.md et PHASE_01_STABILIZATION.md. La version Git était antérieure à cette capture. Aucun journal consulté ne permet d’attribuer le retour à la version Git à un outil ou une personne. L’échec de test_lock est expliqué et reste ouvert. Aucun fichier de référence, test ou notebook n’a été modifié.

## 9. Plan expérimental à valider

Les critères ci-dessous sont des objectifs proposés avant essais. Ils ne sont ni des résultats ni des seuils appliqués. Les coûts GPU sont des ordres de grandeur pour RTX 3070, hors préparation et examen humain. Les huit époques historiques durent environ 124 s pour M2 et 138 s pour M4. Trois plis à budget similaire représentent environ 6–7 minutes de calcul brut par configuration, avec marge pour chargement et évaluation. Les temps CPU dépendent du nombre de scènes.

|Priorité et hypothèse|Méthode et notion du cours|Mesures et critère proposé|Coût estimé|
|---|---|---|---|
|P0 — Des recadrages gonflent potentiellement la validation|Revue des liens et regroupement par composantes, invariance d’échelle et homographie|Zéro intersection de groupes et zéro recouvrement confirmé entre plis. Publier la couverture des scènes et des classes.|0 GPU, 10–30 min de revue CPU et humaine initiale|
|P1 — Les alertes permanentes sont favorisées par le critère|Sur validation interne seulement, contraindre le FPR et comparer aux seuils historiques. Étudier le seuil pixel séparément. ROC, PR et segmentation binaire.|Cible macro FPR ≤0,25, rappel ≥0,50, accuracy équilibrée ≥0,60, Dice brut sans recul >0,01. Si aucun candidat n’est admissible, le signaler.|Scores archivés en quelques secondes CPU pour diagnostic, 1–3 min GPU pour cartes de validation hors apprentissage|
|P1 — Les points redondants amplifient les répétitions|Tester séparément dédoublonnage spatial puis cohérence des supports SIFT. Conserver ratio, RANSAC et morphologie fixes au premier essai.|Baisse absolue du FPR ≥0,10, perte de rappel ≤0,05 et de Dice ≤0,02, gain dans ≥2 plis sur 3.|0 GPU, environ 1–5 min CPU par passage sur les bases CoMoFoD|
|P1 — Le choix d’époque influence le compromis|Référence M2 à paramètres constants, journaliser BCE image, BCE pixel, Dice et pertes validation à seuil fixe. Comparer arrêt anticipé et dernière époque du même entraînement.|Acc. équilibrée +0,03 ou Dice +0,03, autre mesure en recul ≤0,01 et FPR sans hausse, dans ≥2 plis sur 3.|8–12 min GPU pour trois plis M2, 9–14 min supplémentaires si M4 justifié|
|P2 — Le fond limite le rappel pixel|Ablation M2 BCE seule contre BCE + Dice, même initialisation et mêmes vues. Réutiliser le bras de référence compatible.|Gain de Dice ≥0,03 et rappel pixel en hausse, surface fausse sur authentiques en hausse ≤0,005, FPR sans hausse.|8–12 min GPU par bras supplémentaire|
|P2 — Le format ou le filtre fragilise le transfert|Une variable à la fois. Comparer RGB au médian puis tester la recompression homogène sur copies de validation des deux classes. Histogrammes, filtrage et quantification.|Réduire l’écart de performance entre conditions d’au moins 0,03 en accuracy équilibrée sans perte de Dice >0,01 sur originaux. Vérifier séparément chaque domaine.|1–3 min GPU pour inférence seule, 8–15 min par entraînement supplémentaire|

**Ordre conseillé avant la soutenance.** P0, diagnostic de calibration et ablation SIFT, puis une référence groupée M2 si le temps le permet. Les seuils des anciens réseaux peuvent être décrits sur leur validation historique. Toute nouvelle estimation hors pli exige des poids n’ayant jamais vu ce pli. Aucun gain ne sera annoncé sur la seule base des critères proposés.

## 10. Reproduction et arrêt

Depuis la racine, avec Python de .venv-gpu, exécuter les modules `scripts.phase1_errors`, `scripts.phase1_sift` et `scripts.phase1_overlap` avec l’option `-B -m`. Les calculs de cette phase utilisent le CPU. Les scripts lisent les archives V3/V4 et le manifeste V2. Les [métriques complètes](phase1/metrics.csv) incluent les quartiles, les matrices, la spécificité et les mesures pixel. Pour lire le CSV des strates dans pandas, préserver le code NA avec keep_default_na=False. Les contrôles du notebook et les inspections visuelles ont été effectués séparément.

**Fin de phase 1.** Analyse descriptive terminée. Aucun changement de seuil définitif, poids, architecture, partition, interface ou verrou. Aucune autorisation de phase 2 présumée.


# Avenant à l’étude de cadrage d’Aicha et Malak · données V2

L’étude initiale docs/etude_datasets.pdf reste intacte. La décision actuelle rend **CASIA CMFD obligatoire dans B**. CoMoFoD fournit la référence expérimentale, COVERAGE mesure la généralisation à des objets naturellement similaires, CASIA diversifie les scènes natives.

## EDA descriptive

Sur les lignes BASE admises hors réserve, sans répéter les dégradations CoMoFoD. Moyennes par image, surfaces sur les seules falsifications. Les populations ne sont pas indépendantes au sein d’une famille.

| Corpus | n | Gris moyen | Contraste | Entropie bits | Var. Laplacien | Bruit estimé | Contours | Union moyenne | Composantes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CoMoFoD | 398 | 131,47 | 49,46 | 7,17 | 1 899 | 4,91 | 16,7 % | 5,52 % | 2,25 |
| COVERAGE | 182 | 116,21 | 56,32 | 7,30 | 1 112 | 1,39 | 9,4 % | 24,38 % | 1,91 |
| CASIA CMFD | 1 876 | 111,36 | 56,32 | 7,31 | 2 197 | 3,20 | 13,8 % | 9,50 % | 2,46 |

![Histogrammes des trois corpus](../../results/eda/figures/histograms.png)

Les histogrammes 256 niveaux pondèrent les pixels. Les moyennes ci-dessus donnent un poids égal aux images. Contraste = écart type du gris, entropie de Shannon en base 2, contours = fraction Canny 100/200. Texture globale par moyenne des valeurs absolues du Laplacien et texture locale par écart type du gris dans l’union. La variance du Laplacien augmente aussi avec les détails et le bruit. Le bruit est approché par la médiane absolue du détail diagonal de Haar 2 × 2 divisée par 0,67449 après normalisation par 2. Cette estimation suppose un détail centré proche d’un bruit gaussien. Compression, motifs et relief faussent les deux indicateurs.

COVERAGE présente des unions proportionnellement plus grandes et des contours moins denses. Les résultats de localisation entre corpus devront être comparés par taille. Les 91 couples ne constituent pas un échantillon représentatif de tout type de fraude. Dans CASIA train, 845 des 1 071 positifs sont TIFF, 226 JPEG. Les 805 négatifs sont 785 JPEG et 20 BMP. Une séparation par format serait trompeuse. Prévoir une comparaison sur le sous-ensemble JPEG et publier les métriques par format, classe et origine avec leurs effectifs. Ne pas introduire de recompression corrective sans expérience contrôlée.

## Cas critiques à distinguer

- CASIA arc20024, falsification 02165, union proche de 0,22 %. Une signature de petite taille peut être perdue au sous-échantillonnage.
- CoMoFoD C008, écart type local 1,32 sur 255. Des zones presque uniformes offrent peu de points stables.
- COVERAGE V001, emballages naturellement similaires. Une répétition visuelle n’est pas une preuve de duplication. Comparer les faux positifs des originaux aux erreurs de localisation des falsifications.

Ces exemples préparent l’analyse des erreurs. Aucun nouveau score n’est produit. Mesurer séparément FP/FN et Dice/IoU sur tous les vrais positifs de référence, y compris ceux classés négatifs.

## Fichiers d’analyse

Le notebook notebooks/06_EDA_V2.ipynb contient les sorties de lecture et cinq figures agrégées. Sous results/eda, les tables all_stats, base_stats, regions_stats contiennent effectifs, moyennes, écarts types, quantiles et extrêmes par corpus et classe. formats, dimensions, missing, transformations et histograms complètent l’inventaire. Les valeurs absentes sur les authentiques et la direction absente sur CoMoFoD sont structurelles. Les dégradations sont identifiées par code et niveau documentaire, sans invention de paramètres manquants. Les grilles local_examples, local_hard, local_C099 et local_coverage_mismatch restent sur le poste, hors Git.

[Qualité](../../results/eda/figures/quality.png) · [Dimensions](../../results/eda/figures/dimensions.png) · [Masques](../../results/eda/figures/masks.png) · [Classes, scènes, transformations et exclusions](../../results/eda/figures/composition.png)

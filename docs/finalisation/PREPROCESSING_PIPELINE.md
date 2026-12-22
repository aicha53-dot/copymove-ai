# Traitement reproductible des images et des masques

La classe historique src.pipeline.ImageDataset reste disponible. src.dataset_v2.ImageDatasetV2 reprend sa géométrie et ajoute la classe image. La configuration configs/data_v2.json définit chemins, graine, réserve, distances et profils. Les paramètres des six traitements sont définis dans transform. Les tableaux *_v2.csv incluent des exclusions. Les manifestes expérimentaux sont directement chargeables.

```python
from pathlib import Path
import pandas as pd
from torch.utils.data import DataLoader
from src.dataset_v2 import ImageDatasetV2

root = Path.cwd()
df = pd.read_csv(root/'data/processed/v2/experiment_B.csv', keep_default_na=False)
dataset = ImageDatasetV2(root, df, mode='rgb', augment=False)
x, mask, valid, label = next(iter(DataLoader(dataset, batch_size=4, num_workers=0)))
```

1. Auditer le décodage 8 bits et l’orientation EXIF (1 ou absente). Refuser les orientations non traitées plutôt que de retourner une seule modalité. Les rotations diagnostiques CASIA ne sont pas appliquées au réseau.
2. Décoder en RGB, sans canal alpha, et lire le PNG d’union 0/1. Contrôler classe et forme. Aucune recompression des images originales.
3. Conserver le rapport d’aspect et compléter par padding centré pour 256 × 256, taille historique compatible avec le réseau. Réduction par aire, agrandissement linéaire et nearest pour les masques. Contrôler la survie d’au moins un pixel positif. Une petite région individuelle peut rétrécir ou disparaître malgré la survie de l’union.
4. Normaliser les couleurs par 255 et construire une zone valide qui exclut le padding du calcul de perte. Sorties float32 CHW 3 × 256 × 256, cible et zone valide 1 × 256 × 256, classe int64. Seul le train peut activer une réflexion horizontale simultanée des trois tenseurs, de probabilité 0,5. Fixer la graine PyTorch avant toute future itération aléatoire.
5. Profils candidats sans choix final : rgb minimal, clahe sur L de Lab (limite 2, grille 8 × 8), gaussian 3 × 3 σ 0,8, median 3, bilateral diamètre 5 et sigmas 25, nlm h et hColor 3, fenêtres 7 et 21. Des filtres peuvent effacer bruit, contours ou traces de compression, et CLAHE peut amplifier des contrastes artificiels. Comparer uniquement sur développement.
6. balanced_weights propose des poids inverses par couple corpus–classe, uniquement pour le train. Tester ultérieurement la sensibilité au suréchantillonnage des mêmes scènes. Le biais de format CASIA exige une analyse séparée, même avec des lots équilibrés. Aucun échantillonneur ou filtre n’est imposé.

Les tests comparent les sorties historiques et V2, la synchronisation de la réflexion, les six traitements et les lots des trois corpus. Aucun modèle n’est entraîné par ce code.

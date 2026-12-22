# Reconstituer les données V2 sous Windows

Depuis la racine du dépôt, utiliser le [profil CPU de phase 1](REPRODUCIBILITY_GUIDE.md). L’espace libre mesuré avant acquisition était de 81 872 887 808 octets. Les chemins relatifs figurent dans configs/data_v2.json. Conserver les dossiers bruts, les partitions et la sauvegarde de phase 1. Les notebooks historiques peuvent réécrire des artefacts et ne sont pas nécessaires ici.

## Sources

- [CoMoFoD](https://www.vcl.fer.hr/comofod/download.html) et [COVERAGE](https://github.com/wenbihan/coverage) déjà présents. Lire leurs conditions, citer les auteurs et ne pas redistribuer les données. Le lien OneDrive officiel COVERAGE a renvoyé 403 à la sonde HTTP. La dernière archive n’a donc pas été comparée bit à bit.
- [BusterNet, données CASIA CMFD](https://github.com/isi-vista/BusterNet/tree/1ab82546c661e9b9ee1f600bbfc462b06249e768/Data/CASIA-CMFD) fournit les trois listes, l’archive GT_Mask.tar.gz, le notebook et le ReadMe. Les six fichiers ont été vérifiés contre les identifiants de blobs GitHub. Le [HDF5 des auteurs](https://drive.google.com/file/d/1GSwex77B8cQ6nyTYOMffwex8Hry_L_x7/view?usp=sharing) renvoyait 404. Le notebook mentionne X et Y, 256 × 256 et l’inversion RGB/BGR, sans que le contenu HDF5, ses indices ou ses types aient pu être vérifiés. Aucun besoin de h5py avec les images natives.
- Le site CASIA initial étant indisponible lors de la recherche, la [distribution révisée de Nam Thanh Pham](https://github.com/namtpham/casia2groundtruth) hébergée sur [Drive](https://drive.google.com/file/d/1IDUgcoUeonBxx2rASX-_QwV9fhbtqdY8/view?usp=sharing) a fourni les images, sans utiliser sa vérité terrain pour l’union. Mise à disposition pour la communauté scientifique. Le dépôt BusterNet encadre le logiciel à des fins académiques ou non commerciales. Aucune licence autonome CASIA couvrant tous les droits de réutilisation des images n’a pu être confirmée auprès du détenteur initial. Conserver l’usage académique local, obtenir confirmation des droits avant toute diffusion.
- Le ZIP public de 2 672 680 418 octets dépasse la limite d’analyse antivirus Drive. Seuls les fichiers image de la liste fermée sont lus par zipfile, avec contrôle CRC des membres lus et conservation de leurs octets. Aucun exécutable ni notebook externe lancé. L’archive de masques est lue membre par membre sans extraction générique. Leurs SHA-256 dans results/data_audit/downloads.csv sont des références locales, sans signature officielle.

## Ordre de reproduction

```powershell
$py = ".\.venv-cpu\Scripts\python.exe"
& $py -B scripts/acquire_v2.py
& $py -B scripts/audit_v2.py
& $py -B scripts/casia_v2.py
& $py -B scripts/merge_v2.py
& $py -B scripts/verify_data_v2.py
& $py -B scripts/eda_v2.py
.\scripts\run_tests.ps1 -ProfileName cpu
.\scripts\run_tests.ps1 -ProfileName gpu
```

Vérifier chaque code de sortie avant de poursuivre. Le téléchargement public par curl.exe reprend le fichier .part si le serveur accepte les plages. Si le lien public change, déposer la même archive autorisée dans data/raw/v2/CASIA2.0_revised.zip et contrôler son empreinte. Si le HDF5 redevient disponible, le conserver séparément dans data/raw/v2/CASIA-CMFD-Pos.hd5, sans l’injecter dans ce protocole. Aucun téléchargement complémentaire nécessaire pour cet état.

La vérification des 16 082 anciens fichiers nécessite l’inventaire privé initial. Les seuls ajouts de données permis sont data/raw/v2 et data/processed/v2. Les scripts régénèrent les sorties V2 sous les mêmes noms. Avant de changer une source ou un paramètre, préserver le verrou de référence et choisir une nouvelle version. Comparer results/data_audit/manifest_sha256.json à la version conservée. Les empreintes des onze manifestes sont restées identiques lors de la seconde fusion. Le notebook 06_EDA_V2 relit les sorties et n’entraîne aucun modèle.

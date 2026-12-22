# Data Card · COVERAGE V2

**Rôle.** Test externe exclusivement. [Wen, Zhu, Subramanian, Ng et Winkler](https://github.com/wenbihan/coverage), *COVERAGE – A Novel Database for Copy-Move Forgery Detection*, ICIP 2016. Recherche non commerciale avec citation selon le readme. Pas de redistribution dans Git.

**Composition.** 100 couples annoncés et présents. 200 TIFF couleur, 300 TIFF de masques, 4 MAT et une notice, soit 505 fichiers. Images retenues RGB 8 bits, largeurs 235 à 752 px, hauteurs 190 à 563 px. Transformations documentées par TFlabel, dont rotation, changement d’échelle, translation, éclairage, forme libre et combinaison. Les objets similaires authentiques rendent les faux positifs particulièrement instructifs.

**Qualité.** Les 91 couples admis comptent 182 empreintes de pixels différentes, 91 authentiques et 91 falsifications. Aucun développement. Les masques copy et forged deviennent source et destination 0/1. L’union inclut les deux, paste ne sert pas de cible. Les neuf rejets par grille incompatible et la vérification des différences figurent dans [les conventions](../finalisation/MASK_CONVENTIONS.md). Aucune interpolation de réparation. L’échantillon retenu peut introduire un biais de sélection et a déjà été consulté.

**Version.** Notice locale mentionnant la correction du 27 septembre 2017. Distribution distante non authentifiée. Inventaire SHA-256 du dossier 9c7550930e21167fdba6cce6b13d869dfb6b05671e62adb250c88f1009cd4e99, méthode décrite en phase 1. Manifeste coverage_v2.csv, SHA-256 8834b4b0292e95d72a7e5728a17dd9fb7d8b111071f1ee71a130e8bd64fa0ede.

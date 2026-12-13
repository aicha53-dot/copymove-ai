# CopyMove Forensic AI — Analyse du besoin

## 1. Analyse du besoin (A–H)
| Exigence | Réponse du binôme |
|---|---|
| A. Contexte et problématique | Une région copiée dans la même image conserve souvent couleur, bruit et texture. Détecter sa présence et localiser les régions impliquées, à partir de la seule image suspecte. |
| B. Objectifs | Classification binaire, masque pixel-level, analyse des erreurs et généralisation. |
| C. Utilisateurs | Analystes forensiques, vérificateurs d’images, chercheurs et étudiants ; aide à la décision, pas certification. |
| D. Besoins fonctionnels | Importer une image, valider son format, analyser, afficher score et masque, exporter une synthèse. |
| E. Fonctionnalités intelligentes | Détection Copy-Move, segmentation, visualisation des correspondances et score spatial. |
| F. Données nécessaires | Images authentiques et falsifiées, masques, provenance, transformations, groupes. |
| G. Non fonctionnels | Reproductibilité, confidentialité, latence mesurée, robustesse, contrôle des ressources, lisibilité. |
| H. Évaluation | F1, précision, rappel, spécificité, ROC-AUC, Dice, IoU, faux positifs, latence et écart externe. |

**Périmètre :** pas de détection universelle du splicing, deepfake ou IA générative. Une absence d'indice ne prouve pas l'authenticité.

## 2. Sélection documentaire des datasets
| Corpus | Volume annoncé | Atouts | Limites et usage |
|---|---:|---|---|
| CoMoFoD Small | 200 ensembles ; 10 400 fichiers | 512×512, masques, 5 transformations, 6 posttraitements | Peu de scènes indépendantes ; développement et test interne |
| COVERAGE | 100 couples | Répétitions naturelles, masques source/cible | Petit corpus ; test externe uniquement |
| CASIA CMFD | 1 313 positifs annotés | Diversité | Négatifs, licence, provenance à vérifier ; train conditionnel |
| MICC-F2000 | 2 000 images | Classification | Masques pixel non documentés dans distribution standard |
| USC-ISI CMFD | Corpus synthétique large | Apprentissage profond | Accès, coût et biais à vérifier |

Critères éliminatoires du corpus principal : Copy-Move identifiable, deux classes, masques alignés, accès et licence compatibles. Critères complémentaires : diversité indépendante, transformations, dégradations, coût de calcul.

Sources officielles : [CoMoFoD](https://www.vcl.fer.hr/comofod/download.html), [COVERAGE](https://github.com/wenbihan/coverage), [BusterNet/CASIA](https://github.com/isi-vista/BusterNet). Les 10 400 fichiers correspondent théoriquement à 400 images de base, 9 600 variantes et 400 masques, non à 10 400 scènes.

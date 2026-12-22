# CNN entraîné de zéro vs transfert d'apprentissage — Animals-10

Master IA (DIT), cohorte de mars · Cours de Deep Learning · Devoir de la partie 7
**Auteur : Joseph MUSENGA KABONGO**

**Vidéo de présentation (7–10 min) :** https://drive.google.com/file/d/1wz3K9As92xNm4SKxrZmZzxahlUKTeBv-/view?usp=sharing

## Objectif

Comparer, sur les dix classes d'[Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10) :

- **A** — un CNN conçu et entraîné de zéro (4 blocs convolutifs, Batch Normalization, Dropout) ;
- **B** — un ResNet-18 préentraîné sur ImageNet, adapté par transfert d'apprentissage.

Chaque famille est entraînée avec deux optimiseurs (SGD avec momentum et Adam), soit quatre
expériences. Nous comparons la convergence, les performances par classe et le coût d'entraînement.

## Contenu du dépôt

```text
cnn-animals10-MusengaJoseph/
├── Devoir_Joseph_MUSENGA_KABONGO_M1AI.ipynb          # tout le travail : exploration, exercices 1 à 4, devoir
├── README.md
├── requirements.txt
├── .gitignore
├── artifacts/
│   ├── split.csv           # partition train/val/test de chaque image
│   ├── class_to_idx.json   # correspondance dossier -> indice
│   ├── exclusions.csv      # images exclues et raison (doublons exacts, fichiers illisibles)
│   └── dataset_info.json   # version du dataset, date, effectifs, seed
└── results/                # historiques CSV, tableaux, figures
```

Les données, les poids préentraînés et les checkpoints (`checkpoints/*.pt`) ne sont pas versionnés.

## Environnement

| Élément | Version / matériel |
|---|---|
| Plateforme | Google Colab, GPU NVIDIA Tesla T4 |
| Python | 3.13.18 |
| PyTorch / Torchvision | 2.14.1+cu130 / 0.29.1+cu130 |
| scikit-learn, pandas, matplotlib, Pillow | voir `requirements.txt` |

Les versions exactes sont affichées par la cellule des imports du notebook.

## Données

- **Source :** Animals-10, Alessio Corrado, Kaggle — <https://www.kaggle.com/datasets/alessiocorrado99/animals10>
- **Version et date de téléchargement :** enregistrées dans `artifacts/dataset_info.json`. Nous avons utilisé la dernière version publiée sur Kaggle, fournie par le cache KaggleHub de Colab (`/kaggle/input/animals10`), le 19/12/2026. Après audit : 26 179 images, aucune illisible, aucun doublon exact (MD5).
- **Organisation :** un dossier par classe dans `raw-img/`, noms en italien (`cane`, `cavallo`, …).
  Les indices utilisés par les modèles sont ceux de `class_to_idx.json` (ordre alphabétique des dossiers).

### Téléchargement

- **Avec KaggleHub (recommandé, utilisé sur Colab) :** rien à faire, la cellule « Option B »
  du notebook télécharge le corpus et retrouve le dossier `raw-img`.
- **Manuel :** télécharger l'archive depuis Kaggle, la décompresser et placer `raw-img/` dans
  `data/animals10/`. Le notebook utilise ce dossier s'il existe.

## Protocole

- **Audit du corpus** (exercice 1) : fichiers illisibles, modes de couleur et doublons exacts
  (hachage MD5). Les doublons sont traités avant le découpage : une seule copie est gardée
  si elles sont dans la même classe ; toutes les copies sont exclues si les étiquettes se
  contredisent. Toutes les exclusions sont listées dans `artifacts/exclusions.csv`.
- **Partitions :** 70 % / 15 % / 15 % stratifiées, `random_state=42`, sauvegardées dans
  `artifacts/split.csv`. Les mêmes partitions servent aux quatre expériences.
- **Graine :** 42, réinitialisée avant chaque entraînement (modèle, optimiseur, générateur du DataLoader).
- **Prétraitement :**
  - train : `RandomResizedCrop(224, scale=(0.7, 1))`, `RandomHorizontalFlip`,
    `ColorJitter(0.2, 0.2, 0.2, 0.02)`, normalisation ImageNet ;
  - validation / test : `Resize(256)`, `CenterCrop(224)`, normalisation ImageNet.
- **Budget commun :** images 224 × 224, batch de 32, 15 époques au maximum, arrêt anticipé
  après 4 époques sans amélioration du F1 macro de validation, `ReduceLROnPlateau` (facteur 0,3,
  patience 1), weight decay 1e-4.
- **Learning rate :** LR finder du cours (plage 1e-6 → 1, 100 pas), même règle pour toutes les
  expériences (minimum de la loss lissée / 10). Les valeurs sont dans `results/lr_finder_choices.json`.
- **Métriques par époque (train et validation) :** loss moyenne par image, accuracy, précision,
  rappel et F1 **macro** (`labels=range(10)`, `zero_division=0`), calculées sur toutes les
  prédictions de l'époque. Les métriques de train sont mesurées sur des images augmentées.

### Modèles

| | A — CNN de zéro | B — Transfert |
|---|---|---|
| Architecture | 4 blocs [Conv3×3-BN-ReLU] × 2 + MaxPool (32→64→128→256), GAP, Dropout(0,5) → Linear(256,128) → ReLU → Dropout(0,3) → Linear(128,10) | ResNet-18, tête `Dropout(0,3) → Linear(512,10)` |
| Poids initiaux | aléatoires (Kaiming) | `ResNet18_Weights.IMAGENET1K_V1` |
| Couches entraînées | toutes | `layer4` + tête (`conv1` à `layer3` gelées, BN gelées en mode `eval`) |

| Expérience | Famille | Optimiseur |
|---|---|---|
| A1 | CNN de zéro | SGD, momentum 0,9 |
| A2 | CNN de zéro | Adam |
| B1 | Transfert | SGD, momentum 0,9 |
| B2 | Transfert | Adam |

## Reproduire les expériences

1. Ouvrir `Devoir_Joseph_MUSENGA_KABONGO_M1AI.ipynb` dans Google Colab et choisir un GPU (*Exécution > Modifier le type d'exécution*).
2. Autoriser l'accès à Google Drive quand le notebook le demande : le dossier de travail
   (`MyDrive/DIT/cnn-animals10-MusengaJoseph`) y conserve `results/` et `checkpoints/` si la session se coupe.
3. Pour vérifier le code rapidement, mettre `DEBUG = True` (sous-ensemble fixe de 1 000 / 300 images,
   2 époques, sorties dans `results_debug/`). Remettre `DEBUG = False` pour les vrais résultats.
4. Exécuter toutes les cellules dans l'ordre (*Exécution > Tout exécuter*). Chaque expérience est lancée
   par sa propre cellule (`run_experiment('A1')`, …). Avec `RERUN = False`, une expérience déjà
   terminée est relue depuis le disque au lieu d'être réentraînée.

## Sélection, rechargement et évaluation

- Pour chaque entraînement, le meilleur checkpoint selon le **F1 macro de validation** est sauvegardé dans
  `checkpoints/<expérience>_best.pt`. Il contient le `state_dict`, la configuration du modèle, l'époque,
  les métriques de validation, `class_to_idx` et le prétraitement.
- Une configuration par famille est choisie sur la **validation uniquement**.
- La section 7 du notebook recharge ces deux checkpoints avec `load_checkpoint()` et les évalue sur
  le même ensemble de test.

## Résultats

Partition stratifiée 70/15/15 (seed 42) : 18 325 images en entraînement, 3 927 en validation, 3 927 en test.
Budget commun : 15 époques au maximum, arrêt anticipé (patience 4), `ReduceLROnPlateau` sur le F1 de validation.

| Expérience | Optimiseur | lr initial → final | Époques | Meilleure époque | F1 macro val | Accuracy val | Durée |
|---|---|---|---|---|---|---|---|
| A1 — CNN de zéro | SGD | 2,5e-2 → 2,2e-3 | 15 | 14 | **0,660** | 0,701 | 49,7 min |
| A2 — CNN de zéro | Adam | 2,8e-2 → 8,5e-3 | 7 | 3 | 0,060 | 0,215 | 22,8 min |
| B1 — ResNet-18 | SGD | 5,3e-3 → 4,8e-4 | 15 | 11 | **0,975** | 0,977 | 42,7 min |
| B2 — ResNet-18 | Adam | 3,8e-4 → 1,1e-4 | 15 | 13 | 0,972 | 0,974 | 42,0 min |

Configurations retenues sur la validation : **A1** et **B1**.

### Test final des deux modèles retenus

| Modèle | Loss | Accuracy | Précision macro | Rappel macro | F1 macro |
|---|---|---|---|---|---|
| A1 — CNN de zéro | 0,878 | 0,701 | 0,692 | 0,647 | **0,661** |
| B1 — ResNet-18 | 0,103 | 0,975 | 0,974 | 0,972 | **0,973** |

Figures : `results/courbes_train_val.png`, `results/f1_val_et_lr.png`,
`results/matrices_confusion_test.png`, `results/<expérience>_erreurs.png`.

## Analyse

- **Le transfert d'apprentissage l'emporte nettement** : +31 points de F1 macro au test (0,973 contre 0,661),
  pour un temps d'entraînement comparable. Dès la première époque, le ResNet-18 atteint 0,96 de F1 en validation.
- **Le CNN de zéro n'a pas convergé** en 15 époques : sa courbe monte encore. Il confond surtout les animaux
  proches (Vache → Cheval, Chat → Chien) et s'appuie sur les textures : ses erreurs les plus confiantes sont
  toutes prédites *Araignée*.
- **L'échec d'A2** vient du learning rate : la règle « minimum de la loss / 10 » du LR finder a donné 2,8e-2,
  beaucoup trop élevé pour Adam sur un réseau partant de zéro. Le modèle s'est bloqué sur la classe majoritaire.
  En transfert, SGD et Adam font jeu égal (0,975 contre 0,972).
- **Scheduler (bonus)** : chaque baisse du learning rate est suivie d'un saut du F1 de validation
  (A1 : 0,33 → 0,45 puis 0,54 → 0,61 ; B1 : 0,960 → 0,973).
- **Validation et test concordent** (écarts de ±0,002) : la sélection sur la validation n'a pas biaisé le résultat.
- L'examen des erreurs du ResNet montre que plusieurs images de test sont **mal étiquetées**
  (des poules ou des chevaux classés *vache*, par exemple).

L'analyse complète se trouve dans la section 8 du notebook.

## Limites et pistes d'amélioration

- Une seule graine par expérience : nous ne mesurons pas la variance des résultats.
- Le budget de 15 époques ne suffit pas au CNN de zéro, et la comparaison des optimiseurs de la famille A
  n'est pas concluante à cause de l'échec d'A2.
- Le corpus contient du bruit d'étiquetage, et le hachage MD5 ne détecte pas les quasi-doublons.
- **Pistes :**
  - plus d'époques et un learning rate plus faible pour Adam (≈ 1e-3) ;
  - `OneCycleLR` ;
  - dégel de `layer3` avec des learning rates différenciés ;
  - nettoyage des étiquettes à partir des erreurs confiantes ;
  - hachage perceptuel ;
  - trois graines par expérience.

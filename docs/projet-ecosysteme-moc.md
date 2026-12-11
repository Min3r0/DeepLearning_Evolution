---
title: Projet Écosystème - MOC
aliases: [Projet Écosystème, Projet fil rouge, Écosystème]
tags: [projet, moc, deep-learning, ecosysteme]
type: projet
créé: 2026-10-27
modifié: 2026-12-11
statut: en cours
---

# 🌱 Projet Écosystème — carte du projet

> [!NOTE]
> **Idée**
> Un **même monde 2D** (arène, rochers, graines) peuplé de créatures. À chaque étape on remplace ou on améliore leur **cerveau**, et chaque étape introduit une notion du cours de deep learning. On *voit* l'apprentissage se produire à l'écran.
> Rattaché à [Deep Learning - MOC](deep-learning-moc.md) · chronologie détaillée dans *Historique du projet Deep Learning*.

## Parcours

| # | Étape | Cerveau / méthode | Notions du cours | Statut |
|---|-------|-------------------|------------------|--------|
| 1 | [Écosystème - Étape 1 - Neuroévolution](etape1-neuroevolution.md) | MLP 15→12→2, poids évolués par algorithme génétique | [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md), [Fonction d'activation](fonction-activation.md), [Neuroévolution](neuroevolution.md) | ✅ 2026-10-27 |
| 2 | [Écosystème - Étape 2 - Proies et prédateurs](etape2-proies-predateurs.md) | deux espèces, reproduction naturelle continue (copies mutées), prairie à production fixe | [Lotka-Volterra](lotka-volterra.md), [Co-évolution](co-evolution.md), fitness implicite | ✅ 2026-10-27 |
| 3 | [Écosystème - Étape 3 - Apprentissage par renforcement](etape3-renforcement.md) | une proie apprend par récompenses : DQN puis PPO (PyTorch), face aux prédateurs évolués de l'étape 2 | [Apprentissage par renforcement](apprentissage-renforcement.md), [Fonction de perte](fonction-perte.md), [Rétropropagation](retropropagation.md), [Descente de gradient](descente-gradient.md), [Optimiseur (torch.optim)](optimiseur-torch-optim.md) | ✅ 2026-12-11 |
| 4 | [Écosystème - Étape 4 - Vision par pixels](etape4-vision.md) | la proie voit une image 32 × 32 ; acteur-critique convolutif entraîné par PPO (étape 3 réutilisée) | [CNN](cnn.md), convolution, carte de saillance | ✅ 2026-12-11 |
| 5 | [Écosystème - Étape 5 - Mémoire et saisons](etape5-memoire.md) | l'oasis change de place à chaque saison, les graines sont invisibles la nuit ; PPO récurrent avec un GRU ou un LSTM | [RNN](rnn.md), [LSTM](lstm.md), BPTT, monde partiellement observable | ✅ 2026-12-11 |
| 6 | Neural Cellular Automata | organisme qui pousse et se régénère | [CNN](cnn.md), [Rétropropagation](retropropagation.md) | ⏳ |
| 7 | World model | VAE + RNN, la créature « rêve » | *Autoencodeur* | ⏳ |

```mermaid
flowchart LR
    E1["1 · Neuroévolution<br/>(sans gradient)"] --> E2["2 · Proies / prédateurs"]
    E1 --> E3["3 · Renforcement<br/>(avec gradient)"]
    E3 --> E4["4 · Vision CNN"]
    E3 --> E5["5 · Mémoire RNN"]
    E4 --> E7["7 · World model"]
    E5 --> E7
    E6["6 · Neural Cellular Automata"]
    style E1 fill:#3a9d5d,color:#fff
    style E2 fill:#3a9d5d,color:#fff
    style E3 fill:#3a9d5d,color:#fff
    style E4 fill:#3a9d5d,color:#fff
    style E5 fill:#3a9d5d,color:#fff
```

## Résultats en bref
| Étape | Résultat clé |
|---|---|
| 1 | de 5,7 à 34 graines par vie en 60 générations ; réflexe « vers la graine » de 0,37 à 0,96 |
| 2 | fuite (−0,64) et poursuite (+0,40) émergentes sans fitness ; oscillations de Lotka-Volterra ; course aux armements |
| 3 | sur 50 épisodes de test identiques : hasard 1,2 · neuroévolution (proies de l'étape 2) 8,1 · **DQN 11,4** · **PPO 14,6** graines |
| 4 | mêmes épisodes, même PPO : capteurs 14,6 (sur 360° : 14,4) · pixels + MLP 24,5 · **pixels + CNN 27,0** graines ; mangée dans 22 % des épisodes au lieu de 44 % |
| 5 | 200 épisodes de test : sans mémoire 8,0 · fenêtre de 4 pas 8,9 · GRU 9,0 · **LSTM 10,3** graines · oracle qui voit la nuit 13,9 ; effacer la mémoire du LSTM au crépuscule lui coûte 2,3 graines, celle du GRU rien |

## Organisation des fichiers

```text
DeepLearning_Evolution/
├── projet_ecosysteme/
│   ├── etape1_neuroevolution/        ← code Python de l'étape 1
│   │   ├── config.py  monde.py  cerveau.py  evolution.py  simulation.py
│   │   ├── main.py  entrainement.py  figures.py  requirements.txt
│   │   ├── resultats/   (stats.csv, champions.npz, population_finale.npz)
│   │   └── tests/
│   ├── etape2_predateurs/            ← code Python de l'étape 2
│   │   ├── config.py  monde.py  cerveau.py  mesures.py
│   │   ├── main.py  simulation_longue.py  duels.py  figures.py
│   │   ├── resultats/   (stats.csv, etat_final.npz, film.npz, fossiles/, duels.csv)
│   │   └── tests/
│   ├── etape3_renforcement/          ← code Python de l'étape 3 (PyTorch)
│   │   ├── config.py  environnement.py  reseaux.py  dqn.py  ppo.py
│   │   ├── evaluation.py  figures.py  main.py  extraire_cerveaux.py
│   │   ├── resultats/   (dqn.pt, ppo.pt, *_episodes.csv, *_pertes.csv, evaluation.csv, cerveaux_etape2.npz)
│   │   └── tests/
│   ├── etape4_vision/                ← code Python de l'étape 4 (importe les modules de l'étape 3)
│   │   ├── config_vision.py  vision.py  reseaux_vision.py  ppo_vision.py  temoin_360.py
│   │   ├── evaluation_vision.py  figures_vision.py  main.py
│   │   ├── resultats/   (ppo_cnn.pt, ppo_mlp.pt, ppo_capteurs360.pt, journaux, evaluation.csv)
│   │   └── tests/
│   └── etape5_memoire/               ← code Python de l'étape 5 (importe les modules de l'étape 3)
│       ├── config_memoire.py  saisons.py  reseaux_memoire.py  ppo_memoire.py
│       ├── evaluation_memoire.py  figures_memoire.py  main.py
│       ├── resultats/   (ppo_gru.pt, ppo_lstm.pt, ppo_mlp.pt, ppo_fenetre.pt, ppo_oracle.pt, journaux, evaluation.csv)
│       └── tests/
└── docs/                             ← notes (exportées du coffre Obsidian)
    ├── projet-ecosysteme-moc.md      ← cette note
    ├── etape1-neuroevolution.md · etape2-proies-predateurs.md · etape3-renforcement.md · etape4-vision.md
    │   etape5-memoire.md
    ├── neuroevolution.md · lotka-volterra.md · co-evolution.md   ← fiches concept
    ├── apprentissage-renforcement.md · fonction-perte.md · retropropagation.md
    │   descente-gradient.md · optimiseur-torch-optim.md          ← fiches concept (étape 3)
    ├── cnn.md                                                    ← fiche concept (étape 4)
    ├── rnn.md · lstm.md                                          ← fiches concept (étape 5)
    └── assets/eco1_* · eco2_* · eco3_* · eco4_* · eco5_* (png|gif)        ← figures
```

## Conventions du projet
- **Dépendances** : `numpy`, `pygame-ce`, `matplotlib`, `pillow` (même `.venv` pour toutes les étapes), plus `torch` à partir de l'étape 3 (version CPU : `pip install torch --index-url https://download.pytorch.org/whl/cpu`).
- **Langue** : code et commentaires en français, pour que le code se lise comme la doc.
- **Reproductibilité** : graine aléatoire fixée dans `config.py` (`GRAINE_ALEATOIRE = 42`). Les résultats documentés peuvent donc être reproduits à l'identique (à l'étape 3 : `torch.manual_seed(42)` et un seul fil de calcul PyTorch).
- **Documentation** : chaque étape a sa note (objectif, règles, code, résultats chiffrés, expériences à tenter), et chaque action est consignée dans *Historique du projet Deep Learning*.
- **Figures** : préfixe `eco<numéro d'étape>_` dans `docs/assets/`.

# 🌱 DeepLearning_Evolution

[![CI](https://github.com/Min3r0/DeepLearning_Evolution/actions/workflows/ci.yml/badge.svg)](https://github.com/Min3r0/DeepLearning_Evolution/actions/workflows/ci.yml)
[![Licence MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

**Apprendre le deep learning en regardant des créatures évoluer.**

Un même monde 2D (arène, rochers, graines) est peuplé de créatures. À chaque étape, on remplace ou on
améliore leur **cerveau**, et chaque étape introduit une notion du cours de deep learning : on *voit*
l'apprentissage se produire à l'écran.

![Proies (vert) et prédateurs (rouge) après 60 000 pas d'évolution](docs/assets/eco2_film.gif)

## Parcours

| # | Étape | Cerveau / méthode | Notions | Statut |
|---|-------|-------------------|---------|--------|
| 1 | [Neuroévolution](projet_ecosysteme/etape1_neuroevolution) | MLP 15→12→2, poids évolués par algorithme génétique | MLP, fonctions d'activation, neuroévolution | ✅ |
| 2 | [Proies et prédateurs](projet_ecosysteme/etape2_predateurs) | deux espèces, reproduction continue (copies mutées) | Lotka-Volterra, co-évolution | ✅ |
| 3 | [Apprentissage par renforcement](projet_ecosysteme/etape3_renforcement) | DQN puis PPO, en PyTorch | perte, rétropropagation, descente de gradient | ✅ |
| 4 | [Vision par pixels](projet_ecosysteme/etape4_vision) | PPO + réseau convolutif sur une image locale du monde | CNN, convolution, saillance | ✅ |
| 5 | [Mémoire et saisons](projet_ecosysteme/etape5_memoire) | PPO + réseau récurrent (GRU, LSTM) dans un monde à saisons et à nuits | RNN, LSTM, rétropropagation dans le temps | ✅ |
| 6 | Neural Cellular Automata | organisme qui pousse et se régénère | CNN, rétropropagation | ⏳ |
| 7 | World model | VAE + RNN, la créature « rêve » | autoencodeur | ⏳ |

## Résultats en bref

- **Étape 1** — en 60 générations (≈ 100 s CPU), les créatures passent de **5,7 à 34 graines** mangées en
  moyenne ; le réflexe « tourner vers la graine » passe d'une corrélation de 0,37 à 0,96.
- **Étape 2** — sur 60 000 pas, la fuite des proies et la poursuite des prédateurs émergent sans aucune
  fonction de fitness ; les populations oscillent comme dans le modèle de Lotka-Volterra, et des duels
  entre époques montrent une vraie course aux armements (prédateurs de 10k → 60k : 32 → 87 % de proies mangées).

- **Étape 3** — une seule proie apprend par **renforcement** (récompense +1 par graine, −5 si elle meurt),
  face aux prédateurs évolués de l'étape 2. Après 1 M de pas (≈ 5 min CPU), **DQN** mange **11,4 graines**
  par épisode de test et **PPO 14,6** (2 M de pas, ≈ 4 min), contre 8,1 pour les proies évoluées de l'étape 2 et 1,2 au hasard.
- **Étape 4** — la proie voit le monde sous forme d'**image** 32 × 32 (graines, obstacles, prédateurs) au lieu de
  28 capteurs. Avec le même PPO, un **CNN** mange **27,0 graines** par épisode de test (un MLP sur les mêmes pixels :
  24,5 ; les capteurs de l'étape 3 : 14,6). L'essentiel du gain vient de la richesse de l'image, le reste des convolutions.

Le détail (règles, code, chiffres, figures) est dans la [documentation](docs/README.md).

## Démarrage rapide

```bash
git clone https://github.com/Min3r0/DeepLearning_Evolution.git
cd DeepLearning_Evolution
python -m venv .venv
# Windows : .venv\Scripts\activate   —   Linux / macOS : source .venv/bin/activate
pip install -r requirements.txt

# Étape 1 : regarder l'évolution en direct (pygame)
cd projet_ecosysteme/etape1_neuroevolution
python main.py                                            # cerveaux aléatoires
python main.py --charger resultats/population_finale.npz  # population déjà entraînée

# Étape 2 : l'écosystème proies / prédateurs
cd ../etape2_predateurs
python main.py --charger resultats/etat_final.npz

# Étape 3 : la proie entraînée par renforcement (PyTorch)
cd ../etape3_renforcement
python main.py --agent ppo

# Étape 4 : la proie qui voit en pixels (CNN)
cd ../etape4_vision
python main.py

# Étape 5 : la proie qui se souvient (LSTM) de l'oasis quand vient la nuit
cd ../etape5_memoire
python main.py
```

> [!NOTE]
> Sous Windows avec un Python récent, `pip install pygame` peut échouer à la compilation.
> Le projet utilise **`pygame-ce`** (même API, `import pygame`), qui fournit des wheels précompilées.

## Organisation du dépôt

```text
DeepLearning_Evolution/
├── projet_ecosysteme/
│   ├── etape1_neuroevolution/   code, résultats de référence (resultats/) et tests de l'étape 1
│   ├── etape2_predateurs/       code, résultats de référence (resultats/) et tests de l'étape 2
│   ├── etape3_renforcement/     environnement de renforcement, agents PyTorch, résultats et tests de l'étape 3
│   ├── etape4_vision/           vision par pixels : rendu de l'image, CNN, témoins, résultats et tests (réutilise l'étape 3)
│   └── etape5_memoire/          mémoire : saisons et nuits, PPO récurrent (GRU, LSTM), témoins, résultats et tests (réutilise l'étape 3)
├── docs/                        notes de cours et notes d'étapes (exportées du coffre Obsidian)
│   └── assets/                  figures et GIF
├── .github/                     CI, Dependabot, modèles d'issues et de PR
├── pyproject.toml               configuration ruff et pytest
├── requirements.txt             dépendances d'exécution
└── requirements-dev.txt         outils de développement (ruff, pytest, pre-commit)
```

Chaque étape est **autonome** (ses propres `config.py`, `monde.py`, `cerveau.py`…) : on lance les scripts
depuis le dossier de l'étape. Tous les paramètres réglables sont dans `config.py` (`config_vision.py` à l'étape 4,
`config_memoire.py` à l'étape 5, qui réutilisent les modules de l'étape 3).

## Développement

```bash
pip install -r requirements-dev.txt
pre-commit install
ruff check .
pytest projet_ecosysteme/etape1_neuroevolution
pytest projet_ecosysteme/etape2_predateurs
pytest projet_ecosysteme/etape3_renforcement
pytest projet_ecosysteme/etape4_vision
pytest projet_ecosysteme/etape5_memoire
```

Voir [CONTRIBUTING.md](CONTRIBUTING.md) pour le flux de travail (branches, Conventional Commits, PR).

## Stack

Python · NumPy (réseaux de neurones vectorisés sur toute la population) · pygame-ce (visualiseur) ·
Matplotlib + Pillow (figures et GIF) · PyTorch (réseaux entraînés par gradient, à partir de l'étape 3).

## Licence

[MIT](LICENSE) © 2026 Minero

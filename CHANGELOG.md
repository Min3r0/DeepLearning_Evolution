# Journal des modifications

Format inspiré de [Keep a Changelog](https://keepachangelog.com/fr/1.1.0/) ;
versions selon [SemVer](https://semver.org/lang/fr/).

## [Non publié]

### Ajouté
- Projet Écosystème, étape 5 : mémoire et saisons — monde à saisons (l'oasis change de place tous les 250 pas)
  et à nuits (graines invisibles 40 pas sur 100), agent **PPO récurrent** (GRU ou LSTM, séquences de 64 pas,
  rétropropagation dans le temps), témoins (MLP sans mémoire, fenêtre de 4 observations, oracle qui voit la nuit,
  agent de l'étape 3 tel quel), test d'amnésie, sonde linéaire de la mémoire, figures `eco5_*`, visualiseur et tests.
  Note `docs/etape5-memoire.md`, fiches `docs/rnn.md` et `docs/lstm.md`.

### Modifié
- Étape 3 : `Mondes.placer_graines()` et `Mondes.repousser()` deviennent des points d'extension (comportement
  identique, vérifié : l'agent PPO refait 14,64 graines), pour que l'étape 5 change où poussent les graines.

## [0.3.0] - 2026-12-11

### Ajouté
- Projet Écosystème, étape 3 : apprentissage par renforcement, première partie — environnement vectorisé
  (monde de l'étape 2, prédateurs évolués figés), agent **DQN** (Double DQN, PyTorch), évaluation comparée
  (hasard, neuroévolution, DQN), figures, visualiseur et 12 tests.
- Dépendance `torch` (CI : version CPU).
- Projet Écosystème, étape 3, seconde partie : agent **PPO** (acteur-critique, GAE, perte clippée), comparaison des
  cinq politiques, 4 tests de plus (16), note d'étape `docs/etape3-renforcement.md`.
- Fiches de cours : apprentissage par renforcement, fonction de perte, rétropropagation, descente de gradient,
  optimiseur (`torch.optim`), avec leurs figures.
- Projet Écosystème, étape 4 : vision par pixels — observation en image égocentrique 3 × 32 × 32 (`MondesVision`),
  acteur-critique **convolutif** entraîné avec le PPO de l'étape 3, témoins (MLP sur pixels, capteurs sur 360°),
  évaluation des 6 méthodes, 6 figures `eco4_*`, visualiseur et 16 tests. Note `docs/etape4-vision.md` et fiche
  `docs/cnn.md`.

### Modifié
- Étape 3 : `ppo.entrainer` et `evaluation.evaluer` acceptent d'autres mondes et un autre réseau (paramètres
  facultatifs, résultats inchangés), pour être réutilisés par l'étape 4.

## [0.2.0] - 2026-12-11

### Ajouté
- Socle du dépôt : README, `.gitignore`, `.gitattributes`, `.editorconfig`, `pyproject.toml` (ruff, pytest),
  `requirements*.txt`, pre-commit, guide de contribution, code de conduite, politique de sécurité,
  modèles d'issues et de pull request.
- CI GitHub Actions (lint ruff + tests par étape) et Dependabot.
- Projet Écosystème, étape 1 : neuroévolution (MLP 15→12→2, algorithme génétique) — v0.1.0, 2026-10-27.
- Projet Écosystème, étape 2 : proies et prédateurs (évolution continue, co-évolution) — v0.2.0, 2026-10-27.
- Documentation : notes de cours et notes d'étapes exportées depuis le coffre Obsidian dans `docs/`.

[Non publié]: https://github.com/Min3r0/DeepLearning_Evolution/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/Min3r0/DeepLearning_Evolution/releases/tag/v0.3.0
[0.2.0]: https://github.com/Min3r0/DeepLearning_Evolution/releases/tag/v0.2.0

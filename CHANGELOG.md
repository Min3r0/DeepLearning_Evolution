# Journal des modifications

Format inspiré de [Keep a Changelog](https://keepachangelog.com/fr/1.1.0/) ;
versions selon [SemVer](https://semver.org/lang/fr/).

## [Non publié]

### Ajouté
- Projet Écosystème, étape 3 : apprentissage par renforcement, première partie — environnement vectorisé
  (monde de l'étape 2, prédateurs évolués figés), agent **DQN** (Double DQN, PyTorch), évaluation comparée
  (hasard, neuroévolution, DQN), figures, visualiseur et 12 tests.
- Dépendance `torch` (CI : version CPU).

## [0.2.0] - 2026-12-11

### Ajouté
- Socle du dépôt : README, `.gitignore`, `.gitattributes`, `.editorconfig`, `pyproject.toml` (ruff, pytest),
  `requirements*.txt`, pre-commit, guide de contribution, code de conduite, politique de sécurité,
  modèles d'issues et de pull request.
- CI GitHub Actions (lint ruff + tests par étape) et Dependabot.
- Projet Écosystème, étape 1 : neuroévolution (MLP 15→12→2, algorithme génétique) — v0.1.0, 2026-10-27.
- Projet Écosystème, étape 2 : proies et prédateurs (évolution continue, co-évolution) — v0.2.0, 2026-10-27.
- Documentation : notes de cours et notes d'étapes exportées depuis le coffre Obsidian dans `docs/`.

[Non publié]: https://github.com/Min3r0/DeepLearning_Evolution/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/Min3r0/DeepLearning_Evolution/releases/tag/v0.2.0

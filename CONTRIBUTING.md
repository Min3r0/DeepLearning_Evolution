# Contribuer

Merci de ton intérêt pour le projet ! Ce dépôt sert d'abord de support d'apprentissage du deep learning ;
les contributions (corrections, expériences, nouvelles étapes) sont bienvenues.

## Mise en place

```bash
git clone https://github.com/Min3r0/DeepLearning_Evolution.git
cd DeepLearning_Evolution
python -m venv .venv
# Windows : .venv\Scripts\activate   —   Linux / macOS : source .venv/bin/activate
pip install -r requirements-dev.txt
pre-commit install          # lint automatique à chaque commit
```

## Flux de travail

1. **Jamais de commit direct sur `main`** : la branche est protégée, tout passe par une *pull request*.
2. Crée une branche à partir de `main` :
   - `feat/<sujet>` pour une fonctionnalité ou une nouvelle étape ;
   - `fix/<sujet>` pour une correction ;
   - `docs/<sujet>`, `ci/<sujet>`, `chore/<sujet>` pour le reste.
3. Fais des commits petits et lisibles au format **[Conventional Commits](https://www.conventionalcommits.org/fr/)** :

   ```text
   feat(etape2): ajoute la reproduction sexuée des proies
   fix(etape1): corrige l'occlusion des rayons derrière les rochers
   docs: explique la loi de Lotka-Volterra
   ```

   Types utilisés : `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `ci`, `chore`.
4. Vérifie en local avant de pousser :

   ```bash
   ruff check .
   pytest projet_ecosysteme/etape1_neuroevolution
   pytest projet_ecosysteme/etape2_predateurs
pytest projet_ecosysteme/etape3_renforcement
   ```

   Chaque étape a ses propres modules `config.py`, `monde.py`… : on lance donc pytest **une étape à la fois**.
5. Ouvre la PR en remplissant le modèle (objectif, changements, vérifications, résultats chiffrés).
   La CI doit être verte avant la fusion (*squash merge* recommandé).

## Conventions du code

- Code, commentaires et documentation **en français**, pour que le code se lise comme la doc.
- Tous les paramètres réglables d'une étape sont dans son `config.py`, commentés avec leur effet attendu.
- **Reproductibilité** : la graine `GRAINE_ALEATOIRE = 42` est fixée ; un changement qui modifie les
  résultats de référence (`resultats/`) doit le dire dans la PR et mettre à jour les chiffres de la doc.
- Figures : préfixe `eco<numéro d'étape>_` dans `docs/assets/`.

## Signaler un problème

Utilise les [modèles d'issue](https://github.com/Min3r0/DeepLearning_Evolution/issues/new/choose) :
bug, ou idée / nouvelle expérience.

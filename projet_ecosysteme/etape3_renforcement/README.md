# Étape 3 — Apprentissage par renforcement

Changement de paradigme : il n'y a plus de population ni d'évolution. **Une seule proie apprend** pendant
des milliers d'épisodes, guidée par des **récompenses** (+1 par graine mangée, −5 si elle est mangée ou meurt
de faim). Les poids de son réseau ne sont plus mutés puis sélectionnés : ils sont corrigés par **descente de
gradient**, grâce à une **fonction de perte** et à la **rétropropagation** de PyTorch.

Le monde est celui de l'étape 2 (arène 900 × 900, trois rochers, graines). Les deux prédateurs utilisent des
cerveaux **évolués à l'étape 2**, figés. La proie a les mêmes yeux que les proies de l'étape 2 :
9 rayons × [graine, obstacle, prédateur] + énergie, soit 28 entrées. On peut donc faire jouer les proies
évoluées dans le même environnement et comparer **évolution** et **renforcement** sur les mêmes épisodes de test.

![Visualiseur](../../docs/assets/eco3_visualiseur.png)

| | |
|---|---|
| Observation | 28 entrées (comme les proies de l'étape 2) |
| Actions | 6 actions discrètes : {gauche, tout droit, droite} × {lent, vite} |
| Récompense | +1 par graine, −5 à la mort ; un épisode dure au plus 1 000 pas |
| Réseau DQN | MLP 28 → 64 → 64 → 6 (ReLU), une valeur Q(s, a) par action |

## Résultats (graine 42, 50 épisodes de test identiques)

| Méthode | Graines / épisode | Mangée | Morte de faim | Survit 1 000 pas |
|---|---|---|---|---|
| Hasard | 1,2 | 28 % | 68 % | 4 % |
| Neuroévolution (proies de l'étape 2) | 8,1 | 50 % | 10 % | 40 % |
| **DQN** (1 M de pas, ≈ 5 min CPU) | **11,4** | 56 % | 2 % | 42 % |

![Courbe d'apprentissage](../../docs/assets/eco3_apprentissage.png)

## Lancer

```bash
cd projet_ecosysteme/etape3_renforcement
python main.py                 # regarder l'agent DQN entraîné (A : changer d'agent)
python dqn.py                  # ré-entraîner DQN (1 000 000 de pas, ≈ 5 min CPU)
python evaluation.py           # comparer les méthodes sur les 50 épisodes de test
python figures.py              # figures dans ../../docs/assets
python extraire_cerveaux.py    # ré-extraire les cerveaux de l'étape 2 (déjà fait)
```

## Fichiers

| Fichier | Rôle |
|---|---|
| `config.py` | monde, proie, prédateurs, actions, récompenses, hyperparamètres de DQN |
| `environnement.py` | `Mondes` : B mondes simulés en parallèle (interface `reinitialiser()` / `pas(actions)`) |
| `reseaux.py` | réseaux PyTorch (`ReseauQ`, `ActeurCritique`) |
| `dqn.py` | mémoire de rejeu, ε-greedy, réseau cible, perte de Huber, Double DQN |
| `evaluation.py` | épisodes de test identiques pour toutes les méthodes |
| `figures.py` · `main.py` · `extraire_cerveaux.py` | figures, visualiseur pygame, cerveaux de l'étape 2 |
| `resultats/` | modèle `dqn.pt`, journaux d'entraînement, évaluation, cerveaux de l'étape 2 |
| `tests/` | 12 tests (géométrie, récompenses, fins d'épisode, perte, reproductibilité) |

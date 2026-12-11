# Étape 3 — Apprentissage par renforcement (DQN puis PPO)

Changement de paradigme : il n'y a plus de population ni d'évolution. **Une seule proie apprend** pendant
des milliers d'épisodes, guidée par des **récompenses** (+1 par graine mangée, −5 si elle est mangée ou meurt
de faim). Les poids de son réseau ne sont plus mutés puis sélectionnés : ils sont corrigés par **descente de
gradient**, grâce à une **fonction de perte** et à la **rétropropagation** de PyTorch.

Le monde est celui de l'étape 2 (arène 900 × 900, trois rochers, graines). Les deux prédateurs utilisent des
cerveaux **évolués à l'étape 2**, figés. La proie a les mêmes yeux que les proies de l'étape 2 :
9 rayons × [graine, obstacle, prédateur] + énergie, soit 28 entrées. On peut donc faire jouer les proies
évoluées dans le même environnement et comparer **évolution** et **renforcement** sur les mêmes épisodes de test.

![Visualiseur (agent PPO)](../../docs/assets/eco3_visualiseur_ppo.png)

| | |
|---|---|
| Observation | 28 entrées (comme les proies de l'étape 2) |
| Actions | 6 actions discrètes : {gauche, tout droit, droite} × {lent, vite} |
| Récompense | +1 par graine, −5 à la mort ; un épisode dure au plus 1 000 pas |
| Réseau DQN | MLP 28 → 64 → 64 → 6 (ReLU), une valeur Q(s, a) par action |
| Réseaux PPO | acteur 28 → 64 → 64 → 6 (probabilités π(a \| s)) et critique 28 → 64 → 64 → 1 (valeur V(s)), tanh |

## Résultats (graine 42, 50 épisodes de test identiques)

| Méthode | Graines / épisode | Mangée | Morte de faim | Survit 1 000 pas |
|---|---|---|---|---|
| Hasard | 1,2 | 28 % | 68 % | 4 % |
| Neuroévolution (proies de l'étape 2) | 8,1 | 50 % | 10 % | 40 % |
| **DQN** (1 M de pas, ≈ 5 min CPU) | **11,4** | 56 % | 2 % | 42 % |
| **PPO** (2 M de pas, ≈ 4 min CPU), action la plus probable | **14,6** | 44 % | 0 % | 56 % |
| PPO, action tirée selon π | 16,5 | 50 % | 0 % | 50 % |

![Courbe d'apprentissage](../../docs/assets/eco3_apprentissage.png)

PPO apprend aussi des réflexes plus nets : se tourner vers une graine (corrélation +0,77) et fuir un prédateur (−0,83),
contre +0,24 et −0,64 pour les proies évoluées de l'étape 2 ([figure](../../docs/assets/eco3_reflexes.png)).

## Lancer

```bash
cd projet_ecosysteme/etape3_renforcement
python main.py --agent ppo     # regarder l'agent PPO entraîné (A : changer d'agent)
python dqn.py                  # ré-entraîner DQN (1 000 000 de pas, ≈ 5 min CPU)
python ppo.py                  # ré-entraîner PPO (2 000 000 de pas, ≈ 4 min CPU)
python evaluation.py           # comparer les méthodes sur les 50 épisodes de test
python figures.py              # figures dans ../../docs/assets
python extraire_cerveaux.py    # ré-extraire les cerveaux de l'étape 2 (déjà fait)
```

## Fichiers

| Fichier | Rôle |
|---|---|
| `config.py` | monde, proie, prédateurs, actions, récompenses, hyperparamètres de DQN et de PPO |
| `environnement.py` | `Mondes` : B mondes simulés en parallèle (interface `reinitialiser()` / `pas(actions)`) |
| `reseaux.py` | réseaux PyTorch (`ReseauQ`, `ActeurCritique`) |
| `dqn.py` | mémoire de rejeu, ε-greedy, réseau cible, perte de Huber, Double DQN |
| `ppo.py` | collecte, avantages GAE, perte « clippée » + critique + entropie |
| `evaluation.py` | épisodes de test identiques pour toutes les méthodes |
| `figures.py` · `main.py` · `extraire_cerveaux.py` | figures, visualiseur pygame, cerveaux de l'étape 2 |
| `resultats/` | modèles `dqn.pt` et `ppo.pt`, journaux d'entraînement, évaluation, cerveaux de l'étape 2 |
| `tests/` | 16 tests (géométrie, récompenses, fins d'épisode, pertes DQN et PPO, GAE, reproductibilité) |

Note détaillée : [docs/etape3-renforcement.md](../../docs/etape3-renforcement.md).

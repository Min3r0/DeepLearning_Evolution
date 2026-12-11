# Étape 5 — Mémoire et saisons (réseaux récurrents GRU / LSTM)

Jusqu'ici, tout ce dont la proie avait besoin pour décider était **sous ses yeux**. Cette étape change le monde
pour que ce ne soit plus vrai, puis donne à la proie une **mémoire** : un réseau récurrent (GRU ou LSTM) dont
l'état caché est transmis d'un pas au suivant. L'algorithme reste le PPO de l'étape 3, adapté aux séquences
(rétropropagation dans le temps sur 64 pas). Mêmes prédateurs évolués, mêmes actions et récompenses, graine 42.

![Visualiseur (agent LSTM, la nuit)](../../docs/assets/eco5_visualiseur.png)

![Le monde à saisons](../../docs/assets/eco5_monde.png)

| | |
|---|---|
| Saisons | 4 saisons de 250 pas ; à chaque saison, l'**oasis** (rayon 110, 12 graines qui y repoussent) fleurit ailleurs, à ≥ 250 unités ; 4 graines « sauvages » ailleurs |
| Nuits | cycle de 100 pas : 60 de jour, 40 de **nuit** où le canal « graine » des capteurs est éteint |
| Observation | les 28 capteurs de l'étape 3 + la lumière (29 entrées) ; jamais la position de l'oasis |
| Réseaux | MLP sans mémoire (12 615 poids) · MLP sur une fenêtre des 4 dernières observations (23 751) · **GRU** (27 783) · **LSTM** (36 103) · oracle qui voit les graines la nuit (12 615) |
| Récurrent | dense 29 → 64 (tanh) → cellule GRU/LSTM de 64 → têtes acteur et critique sur [x, h] (128 nombres) |
| Algorithme | PPO de l'étape 3, 16 mondes, 5 M de pas, séquences de 64 pas avec l'état caché stocké au début |

## Résultats (graine 42, 200 épisodes de test identiques)

| Méthode | Graines / épisode | dont jour | dont nuit | Mangée | Survit 1 000 pas | Entraînement (1 cœur) |
|---|---|---|---|---|---|---|
| Hasard | 0,3 | 0,2 | 0,1 | 14 % | 2 % | – |
| PPO étape 3 tel quel (sans réentraîner) | 5,2 | 4,1 | 1,1 | 24 % | 20 % | – |
| PPO sans mémoire (MLP) | 8,0 | 6,2 | 1,7 | 20 % | 32 % | 14 min |
| PPO fenêtre de 4 pas (témoin) | 8,9 | 7,1 | 1,8 | 38 % | 32 % | 15 min |
| PPO mémoire GRU | 9,0 | 7,2 | 1,8 | 14 % | 40 % | 30 min |
| **PPO mémoire LSTM** | **10,3** | **8,8** | 1,5 | 14 % | **43 %** | 32 min |
| LSTM amnésique (mémoire effacée au crépuscule) | 8,0 | 7,1 | 0,9 | 10 % | 40 % | – |
| PPO oracle (voit les graines la nuit, plafond) | 13,9 | 8,3 | 5,6 | 35 % | 33 % | 14 min |

![Comparaison](../../docs/assets/eco5_comparaison.png)

Différences **appariées** sur les mêmes 200 mondes (moyenne ± erreur type) :

| Comparaison | Total | Jour | Nuit |
|---|---|---|---|
| LSTM − MLP | **+2,4 ± 0,8** | +2,6 ± 0,7 | −0,2 ± 0,2 |
| LSTM − LSTM amnésique | **+2,3 ± 0,7** | +1,7 ± 0,6 | +0,6 ± 0,15 |
| GRU − MLP | +1,1 ± 0,8 | | |
| GRU − GRU amnésique | 0,0 ± 0,7 | | |
| fenêtre − MLP | +0,9 ± 0,8 | | |
| oracle − MLP | +6,0 ± 1,0 | | +3,9 ± 0,4 |

- Le **LSTM se sert de sa mémoire** : lui effacer l'état caché au crépuscule coûte 2,3 graines, surtout le
  lendemain matin (il retrouve l'oasis plus vite) et un peu la nuit.
- Le **GRU n'a pas appris à s'en servir** : l'effacer ne change rien. Il fait à peine mieux que le MLP.
- La fenêtre de 4 pas aide un peu (+0,9) mais ne couvre pas une nuit de 40 pas.
- L'oracle montre ce qu'il reste à gagner la nuit (+3,9) : aucun agent à mémoire ne l'exploite vraiment.
- **Sonde** : une régression linéaire retrouve la distance à l'oasis dans l'état caché la nuit (R² 0,32 LSTM,
  0,41 GRU) mais plus dans la couche cachée du MLP (0,04) ; la direction de l'oasis, elle, n'est codée
  linéairement par personne ([figure](../../docs/assets/eco5_sonde.png)).
- Autres figures : [cycle jour-nuit](../../docs/assets/eco5_cycle.png),
  [trajectoires](../../docs/assets/eco5_trajectoires.png), [apprentissage](../../docs/assets/eco5_apprentissage.png).

Deux mondes essayés avant celui-ci (oasis alternant entre deux sites, souvenir à garder 200 à 400 pas) n'ont
rien donné : la mémoire n'apprend pas un souvenir qui ne sert qu'au-delà de la fenêtre de rétropropagation,
et le MLP contournait le problème en attendant sur place. Détails dans la note de l'étape.

## Lancer

```bash
cd projet_ecosysteme/etape5_memoire
python main.py                        # regarder l'agent (A : LSTM -> GRU -> MLP -> fenêtre -> oracle ; M : effacer la mémoire)
python ppo_memoire.py --agent lstm    # ré-entraîner (gru, lstm, mlp, fenetre, oracle ; 5 M de pas, 15 à 35 min CPU)
python evaluation_memoire.py          # comparer toutes les méthodes sur les 200 épisodes de test
python figures_memoire.py             # figures eco5_* dans ../../docs/assets
```

Cette étape **importe les modules de l'étape 3** (`environnement`, `ppo`, `reseaux`, `config`) :
`config_memoire.py` ajoute `../etape3_renforcement` à la fin du chemin d'import. La classe `Mondes` de
l'étape 3 a reçu deux points d'extension (`placer_graines`, `repousser`) sans changer son comportement.

## Fichiers

| Fichier | Rôle |
|---|---|
| `config_memoire.py` | saisons, nuits, oasis, taille de la mémoire, budget PPO (+ chemin vers l'étape 3) |
| `saisons.py` | `MondesSaisons` (oasis mobile, nuits), `MondesOracle`, `MondesFenetre` |
| `reseaux_memoire.py` | `ActeurCritiqueRecurrent` (GRU ou LSTM) |
| `ppo_memoire.py` | PPO récurrent (séquences de 64 pas) et entraînement des 5 agents (`--agent`) |
| `evaluation_memoire.py` | évaluation jour / nuit / saison, test d'amnésie, enregistrement de la mémoire |
| `figures_memoire.py` · `main.py` | figures (dont la sonde linéaire), visualiseur pygame |
| `resultats/` | `ppo_{gru,lstm,mlp,fenetre,oracle}.pt`, journaux d'entraînement, `evaluation.csv` |
| `tests/` | 21 tests (nuit, oasis, saisons, reproductibilité, `derouler` = `pas`, gradient à travers le temps, la mémoire du LSTM sert…) |

Note détaillée : [docs/etape5-memoire.md](../../docs/etape5-memoire.md) · fiches de cours :
[docs/rnn.md](../../docs/rnn.md), [docs/lstm.md](../../docs/lstm.md).

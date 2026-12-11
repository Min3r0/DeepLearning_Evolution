# Étape 4 — Vision par pixels (réseau convolutif)

La proie ne reçoit plus 28 capteurs préparés à la main (étape 3) mais une **image** de 32 × 32 pixels du monde
autour d'elle, avec 3 canaux : graines, obstacles, prédateurs. Un **réseau convolutif (CNN)** apprend seul à y
repérer ce qui compte. L'algorithme est **le même PPO** qu'à l'étape 3, réutilisé sans modification ; le monde,
les prédateurs évolués, les actions, les récompenses et les 50 épisodes de test sont identiques (graine 42).

![Visualiseur (agent CNN)](../../docs/assets/eco4_visualiseur.png)

![Ce que voit la proie](../../docs/assets/eco4_vue.png)

| | |
|---|---|
| Observation | image égocentrique 3 × 32 × 32 (carré de 320 unités, le haut = devant la proie) + énergie |
| Réseau | conv 4×4/2 (16) → conv 3×3/2 (32) → conv 3×3/1 (32) → dense 128 → acteur (6) et critique (1) ; 118 231 poids |
| Témoins | MLP de l'étape 3 sur les 3 073 pixels (402 247 poids) ; capteurs de l'étape 3 répartis sur 360° |
| Algorithme | PPO de l'étape 3 (16 mondes, 2 M de pas, mêmes hyperparamètres) |

## Résultats (graine 42, 50 épisodes de test identiques)

| Méthode | Graines / épisode | Mangée | Survit 1 000 pas | Entraînement (1 cœur) |
|---|---|---|---|---|
| Hasard | 1,2 | 28 % | 4 % | – |
| Neuroévolution (proies de l'étape 2) | 8,1 | 50 % | 40 % | – |
| PPO capteurs 240° (étape 3) | 14,6 | 44 % | 56 % | 4 min |
| PPO capteurs 360° (témoin) | 14,4 | 42 % | 58 % | 5 min |
| PPO pixels, MLP (témoin) | 24,5 | 24 % | 76 % | 25 min |
| **PPO pixels, CNN** | **27,0** | **22 %** | **78 %** | 49 min |

![Comparaison](../../docs/assets/eco4_comparaison.png)

- Voir derrière soi ne suffit pas : les capteurs sur 360° font autant que sur 240°.
- L'image, plus riche (tous les objets, sans trou entre les rayons ni rocher qui masque), fait +68 % même avec un MLP.
- Les convolutions ajoutent +2,5 graines (+10 %) avec 3,4 fois moins de poids et un apprentissage plus rapide.
- Réflexes : vers la graine +0,90, fuite du prédateur −0,87, y compris pour un objet situé derrière la proie
  ([figure](../../docs/assets/eco4_reflexes.png)) ; filtres appris et carte de saillance :
  [eco4_filtres](../../docs/assets/eco4_filtres.png), [eco4_saillance](../../docs/assets/eco4_saillance.png).

## Lancer

```bash
cd projet_ecosysteme/etape4_vision
python main.py                     # regarder l'agent CNN (A : CNN -> MLP -> capteurs de l'étape 3)
python ppo_vision.py               # ré-entraîner le CNN (2 000 000 de pas, ≈ 30 à 50 min CPU)
python ppo_vision.py --reseau mlp  # témoin : MLP sur les pixels (≈ 25 min)
python temoin_360.py               # témoin : capteurs de l'étape 3 sur 360° (≈ 5 min)
python evaluation_vision.py        # comparer les 6 méthodes sur les 50 épisodes de test
python figures_vision.py           # figures eco4_* dans ../../docs/assets
```

Cette étape **importe les modules de l'étape 3** (`environnement`, `ppo`, `evaluation`, `reseaux`, `config`) :
`config_vision.py` ajoute `../etape3_renforcement` au chemin d'import.

## Fichiers

| Fichier | Rôle |
|---|---|
| `config_vision.py` | taille de l'image, canaux, architecture du CNN (+ chemin vers l'étape 3) |
| `vision.py` | `MondesVision` : les mondes de l'étape 3 avec une observation en pixels (rendu vectorisé) |
| `reseaux_vision.py` | `EncodeurCNN`, `ActeurCritiqueCNN` |
| `ppo_vision.py` | entraînement PPO (`--reseau cnn` ou `mlp`) |
| `temoin_360.py` | témoin : 9 rayons tous les 40° |
| `evaluation_vision.py` · `figures_vision.py` · `main.py` | comparaison, figures, visualiseur pygame |
| `resultats/` | `ppo_cnn.pt`, `ppo_mlp.pt`, `ppo_capteurs360.pt`, journaux d'entraînement, `evaluation.csv` |
| `tests/` | 16 tests (orientation de l'image, murs, mêmes trajectoires que l'étape 3, équivariance des convolutions, gradient, reproductibilité…) |

Note détaillée : [docs/etape4-vision.md](../../docs/etape4-vision.md) · fiche de cours : [docs/cnn.md](../../docs/cnn.md).

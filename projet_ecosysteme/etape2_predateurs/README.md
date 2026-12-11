# Étape 2 — Proies et prédateurs

Deux espèces partagent l'arène. Il n'y a **plus de générations ni de fonction de fitness** : une créature
se reproduit seule (copie mutée de son cerveau) quand elle a assez d'énergie, et meurt de faim, de vieillesse
ou mangée. La sélection naturelle suffit à faire émerger la **fuite** chez les proies et la **poursuite**
chez les prédateurs, avec des cycles de populations proches du modèle de Lotka-Volterra.

![Film des 3 000 derniers pas](../../docs/assets/eco2_film.gif)

| | Proies | Prédateurs |
|---|---|---|
| Vision | 9 rayons sur 240°, portée 160 (graine, obstacle, prédateur) | 7 rayons sur 80°, portée 260 (proie, obstacle) |
| Cerveau | MLP 28→12→2 (374 poids) | MLP 15→12→2 (218 poids) |
| Corps | vitesse 3,0, rotation 0,30 rad | vitesse 3,4, rotation 0,13 rad, 120 pas de digestion |

## Lancer

```bash
cd projet_ecosysteme/etape2_predateurs
python main.py                                    # nouvel écosystème (prédateurs à t = 2 000)
python main.py --charger resultats/etat_final.npz # écosystème de référence après 60 000 pas
python simulation_longue.py --pas 60000           # simulation de référence sans affichage (≈ 5 min)
python figures.py                                 # figures dans ../../docs/assets
python duels.py                                   # duels entre époques (≈ 25 min)
```

## Fichiers

| Fichier | Rôle |
|---|---|
| `config.py` | paramètres du monde, de la prairie et des deux espèces |
| `monde.py` | `Espece` (population à taille variable) et `Ecosysteme` (perception, repas, naissances, morts) |
| `cerveau.py` | MLP NumPy et mutation |
| `mesures.py` | mesure des réflexes (attirance, fuite, poursuite, vitesse) |
| `simulation_longue.py` · `duels.py` · `figures.py` · `main.py` | simulation, duels entre époques, figures, visualiseur |
| `resultats/` | résultats de référence (60 000 pas, graine 42) et fossiles tous les 10 000 pas |
| `tests/` | tests (dont la reproduction exacte des 2 050 premiers pas) |

Note détaillée : [docs/etape2-proies-predateurs.md](../../docs/etape2-proies-predateurs.md).

# Étape 1 — Neuroévolution

Des créatures voient le monde par 7 rayons et décident où aller grâce à un petit **MLP 15→12→2**.
Il n'y a pas de gradient : les 218 poids de chaque cerveau forment un **génome** que l'on fait évoluer par
algorithme génétique (élitisme, tournoi, croisement uniforme, mutation gaussienne).

| Génération 0 | Génération 59 |
|---|---|
| ![génération 0](../../docs/assets/eco1_gen0.gif) | ![génération finale](../../docs/assets/eco1_genfinale.gif) |

## Lancer

```bash
cd projet_ecosysteme/etape1_neuroevolution
python main.py                                            # visualiseur pygame, cerveaux aléatoires
python main.py --charger resultats/population_finale.npz  # population entraînée
python entrainement.py --generations 60                   # entraînement sans affichage (~100 s)
python figures.py --resultats resultats --assets ../../docs/assets
```

Commandes du visualiseur : `ESPACE` pause, `+`/`-` vitesse, `T` turbo, `R` rayons, clic = voir le cerveau
d'une créature, `S` sauvegarder, `ÉCHAP` quitter.

## Fichiers

| Fichier | Rôle |
|---|---|
| `config.py` | tous les paramètres (monde, capteurs, cerveau, évolution, graine 42) |
| `monde.py` | arène, rochers, graines, perception par rayons avec occlusion, déplacements |
| `cerveau.py` | MLP NumPy calculé pour toute la population en une fois (`einsum`) |
| `evolution.py` | sélection par tournoi, croisement uniforme, mutation, élitisme |
| `simulation.py` | boucle d'une génération et statistiques |
| `main.py` · `entrainement.py` · `figures.py` | visualiseur, entraînement sans affichage, figures |
| `resultats/` | résultats de référence (60 générations, graine 42) |
| `tests/` | tests (dont la reproduction exacte de la génération 0) |

Note détaillée : [docs/etape1-neuroevolution.md](../../docs/etape1-neuroevolution.md).

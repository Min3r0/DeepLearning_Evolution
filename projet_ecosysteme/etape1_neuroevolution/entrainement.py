"""
Entraînement SANS affichage (rapide) : fait évoluer la population pendant N générations
et sauvegarde tout ce qu'il faut pour analyser ce qui s'est passé.

Utilisation :
    python entrainement.py                 # 40 générations
    python entrainement.py --generations 100 --sortie resultats

Fichiers produits dans le dossier de sortie :
    stats.csv           une ligne par génération (fitness max / moyenne, graines, survivants...)
    champions.npz       le génome du meilleur individu de chaque génération
    population_finale.npz  toute la dernière population (pour la reprendre dans main.py)
"""
import argparse
import csv
import os
import time

import numpy as np

import config as C
from cerveau import genomes_aleatoires, taille_genome
from evolution import nouvelle_generation
from simulation import evaluer_generation, statistiques


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=40)
    ap.add_argument("--sortie", default="resultats")
    args = ap.parse_args()
    os.makedirs(args.sortie, exist_ok=True)

    rng = np.random.default_rng(C.GRAINE_ALEATOIRE)
    genomes = genomes_aleatoires(C.NB_CREATURES, rng)
    print(f"Population : {C.NB_CREATURES} créatures | génome : {taille_genome()} poids "
          f"({C.NB_ENTREES}→{C.NB_CACHES}→{C.NB_SORTIES})")

    lignes, champions = [], []
    t0 = time.time()
    for g in range(args.generations):
        monde, _ = evaluer_generation(genomes, rng)
        s = statistiques(g, monde)
        lignes.append(s)
        meilleur = int(np.argmax(monde.fitness()))
        champions.append(genomes[meilleur].copy())
        print(f"gén {g:3d} | graines max {s['graines_max']:3d} | moy {s['graines_moyenne']:5.2f} "
              f"| survivants {s['survivants_fin']:2d}/{C.NB_CREATURES} | {time.time() - t0:5.1f}s")
        genomes, _ = nouvelle_generation(genomes, monde.fitness(), rng)

    with open(os.path.join(args.sortie, "stats.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0].keys()))
        w.writeheader()
        w.writerows(lignes)
    np.savez(os.path.join(args.sortie, "champions.npz"), champions=np.array(champions))
    np.savez(os.path.join(args.sortie, "population_finale.npz"), genomes=genomes)
    print(f"Terminé. Résultats dans « {args.sortie}/ »")


if __name__ == "__main__":
    main()

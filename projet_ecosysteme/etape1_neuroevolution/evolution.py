"""
Algorithme génétique : comment passer d'une génération à la suivante.

    génération g  --(évaluation : fitness)-->  sélection  -->  croisement  -->  mutation  -->  génération g+1

Aucune rétropropagation, aucune dérivée : les poids s'améliorent uniquement parce que
les cerveaux qui mangent le plus ont plus de chances d'avoir des « enfants ».
"""
import numpy as np

import config as C


def selection_tournoi(fitness, k, rng):
    """Tire k individus au hasard et renvoie l'indice du meilleur."""
    candidats = rng.integers(0, len(fitness), k)
    return candidats[np.argmax(fitness[candidats])]


def croisement_uniforme(pere, mere, rng):
    """Chaque gène (poids) est pris au hasard chez l'un ou l'autre parent."""
    masque = rng.random(pere.shape) < 0.5
    return np.where(masque, pere, mere)


def mutation(genome, rng, proba=C.PROBA_MUTATION, force=C.FORCE_MUTATION):
    """Ajoute un bruit gaussien N(0, force²) à une fraction `proba` des gènes."""
    masque = rng.random(genome.shape) < proba
    return genome + masque * rng.normal(0, force, genome.shape)


def nouvelle_generation(genomes, fitness, rng):
    """Construit la génération suivante.

    1. Élitisme : les TAUX_ELITE meilleurs passent tels quels (on ne perd jamais le meilleur).
    2. Le reste : deux parents par tournoi -> croisement (proba PROBA_CROISEMENT) -> mutation.
    Retourne (nouveaux_genomes, indices_elite).
    """
    n = len(genomes)
    n_elite = max(1, int(round(C.TAUX_ELITE * n)))
    ordre = np.argsort(fitness)[::-1]
    elite = ordre[:n_elite]

    enfants = [genomes[i].copy() for i in elite]
    while len(enfants) < n:
        p1 = selection_tournoi(fitness, C.TAILLE_TOURNOI, rng)
        if rng.random() < C.PROBA_CROISEMENT:
            p2 = selection_tournoi(fitness, C.TAILLE_TOURNOI, rng)
            enfant = croisement_uniforme(genomes[p1], genomes[p2], rng)
        else:
            enfant = genomes[p1].copy()
        enfants.append(mutation(enfant, rng))
    return np.array(enfants), elite

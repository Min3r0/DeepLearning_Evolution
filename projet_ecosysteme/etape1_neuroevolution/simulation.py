"""
Boucle d'une génération, partagée par le mode visuel (main.py) et le mode sans affichage
(entrainement.py).
"""
import numpy as np

from cerveau import propagation_avant
from monde import Monde


def pas(monde, genomes):
    """Un pas de temps : percevoir -> penser -> agir. Retourne les activations (visualisation)."""
    X = monde.percevoir()
    actions, cachee = propagation_avant(genomes, X)
    monde.agir(actions)
    return X, cachee, actions


def evaluer_generation(genomes, rng, trajectoires=False):
    """Fait vivre une génération complète et renvoie (monde final, historique des positions)."""
    monde = Monde(len(genomes), rng)
    histo = []
    while not monde.termine():
        if trajectoires:
            histo.append((monde.pos.copy(), monde.vivant.copy(), monde.nourriture.copy()))
        pas(monde, genomes)
    return monde, histo


def statistiques(generation, monde):
    f = monde.fitness()
    return {
        "generation": generation,
        "fitness_max": float(f.max()),
        "fitness_moyenne": float(f.mean()),
        "fitness_mediane": float(np.median(f)),
        "graines_max": int(monde.graines.max()),
        "graines_moyenne": float(monde.graines.mean()),
        "graines_total": int(monde.graines.sum()),
        "survivants_fin": int(monde.vivant.sum()),
        "duree": int(monde.t),
        "distance_moyenne": float(monde.distance.mean()),
    }

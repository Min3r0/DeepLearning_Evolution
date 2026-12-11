"""Tests de l'étape 1 : cerveau (MLP), opérateurs génétiques, monde et reproductibilité."""
import csv
import os

import numpy as np
import pytest

import config as C
from cerveau import decouper, genomes_aleatoires, propagation_avant, taille_genome
from evolution import croisement_uniforme, mutation, nouvelle_generation, selection_tournoi
from monde import Monde
from simulation import evaluer_generation, pas, statistiques

ETAPE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------- cerveau
def test_taille_genome_documentee():
    # 15 entrées -> 12 cachés -> 2 sorties = 15*12 + 12 + 12*2 + 2 = 218 poids
    assert C.NB_ENTREES == 2 * C.NB_RAYONS + 1
    assert taille_genome() == 218


def test_decouper_est_une_vue():
    g = genomes_aleatoires(3, np.random.default_rng(0))
    W1, b1, W2, b2 = decouper(g)
    assert W1.shape == (3, C.NB_ENTREES, C.NB_CACHES)
    assert b2.shape == (3, C.NB_SORTIES)
    W1[0, 0, 0] = 123.0
    assert g[0, 0] == 123.0  # modifier la vue modifie le génome


def test_propagation_avant_bornes():
    rng = np.random.default_rng(1)
    g = genomes_aleatoires(10, rng)
    X = rng.uniform(0, 1, (10, C.NB_ENTREES))
    actions, cachee = propagation_avant(g, X)
    assert actions.shape == (10, 2) and cachee.shape == (10, C.NB_CACHES)
    assert np.all(np.abs(actions[:, 0]) <= 1)                       # rotation : tanh
    assert np.all((actions[:, 1] >= 0) & (actions[:, 1] <= 1))      # vitesse : sigmoïde


# ---------------------------------------------------------------- évolution
def test_selection_tournoi_favorise_les_meilleurs():
    rng = np.random.default_rng(2)
    fitness = np.arange(100, dtype=float)
    choix = [selection_tournoi(fitness, 3, rng) for _ in range(500)]
    assert np.mean(choix) > 60  # espérance d'un max de 3 tirages ≈ 74


def test_croisement_et_mutation():
    rng = np.random.default_rng(3)
    pere, mere = np.zeros(218), np.ones(218)
    enfant = croisement_uniforme(pere, mere, rng)
    assert set(np.unique(enfant)) <= {0.0, 1.0}
    m = mutation(np.zeros(218), rng, proba=1.0, force=0.25)
    assert np.all(m != 0)
    assert np.array_equal(mutation(np.zeros(218), rng, proba=0.0), np.zeros(218))


def test_nouvelle_generation_garde_la_taille_et_l_elite():
    rng = np.random.default_rng(4)
    g = genomes_aleatoires(C.NB_CREATURES, rng)
    fitness = rng.uniform(0, 10, C.NB_CREATURES)
    resultat = nouvelle_generation(g, fitness, rng)
    nouveaux = resultat[0] if isinstance(resultat, tuple) else resultat
    assert nouveaux.shape == g.shape
    meilleur = g[int(np.argmax(fitness))]
    assert any(np.array_equal(meilleur, n) for n in nouveaux)  # élitisme


# ---------------------------------------------------------------- monde
def test_perception_et_un_pas():
    rng = np.random.default_rng(5)
    g = genomes_aleatoires(8, rng)
    monde = Monde(8, rng)
    X = monde.percevoir()
    assert X.shape == (8, C.NB_ENTREES)
    assert np.all((X >= 0) & (X <= 1 + 1e-9))
    pas(monde, g)
    assert monde.t == 1


# ---------------------------------------------------------------- reproductibilité
def test_generation_0_reproduit_les_resultats_de_reference():
    """La génération 0 (graine 42) doit redonner exactement la 1re ligne de resultats/stats.csv."""
    with open(os.path.join(ETAPE, "resultats", "stats.csv"), encoding="utf-8") as f:
        reference = next(csv.DictReader(f))
    rng = np.random.default_rng(C.GRAINE_ALEATOIRE)
    g = genomes_aleatoires(C.NB_CREATURES, rng)
    monde, _ = evaluer_generation(g, rng)
    s = statistiques(0, monde)
    assert s["graines_total"] == int(reference["graines_total"]) == 344
    assert s["survivants_fin"] == int(reference["survivants_fin"])
    assert s["graines_moyenne"] == pytest.approx(float(reference["graines_moyenne"]))

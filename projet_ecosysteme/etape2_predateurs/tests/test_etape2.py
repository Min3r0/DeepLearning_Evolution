"""Tests de l'étape 2 : cerveaux des deux espèces, mutation, écosystème, sauvegarde et reproductibilité."""
import csv
import os

import numpy as np
import pytest

import config as C
from cerveau import genomes_aleatoires, muter, propagation_avant, taille_genome
from mesures import mesurer
from monde import Ecosysteme
from simulation_longue import ligne_stats

ETAPE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTATS = os.path.join(ETAPE, "resultats")


def test_tailles_des_cerveaux_documentees():
    # proie : 3 canaux x 9 rayons + énergie = 28 entrées -> 12 -> 2 = 374 poids
    # prédateur : 2 canaux x 7 rayons + énergie = 15 entrées -> 12 -> 2 = 218 poids
    assert taille_genome(3 * C.PROIE["nb_rayons"] + 1, C.PROIE["nb_caches"]) == 374
    assert taille_genome(2 * C.PREDATEUR["nb_rayons"] + 1, C.PREDATEUR["nb_caches"]) == 218


def test_propagation_avant_bornes():
    rng = np.random.default_rng(0)
    g = genomes_aleatoires(5, rng, 28, 12)
    actions, cachee = propagation_avant(g, rng.uniform(0, 1, (5, 28)), 12)
    assert actions.shape == (5, 2) and cachee.shape == (5, 12)
    assert np.all(np.abs(actions[:, 0]) <= 1)
    assert np.all((actions[:, 1] >= 0) & (actions[:, 1] <= 1))


def test_muter_ne_touche_qu_une_fraction_des_poids():
    rng = np.random.default_rng(1)
    parent = np.zeros(10_000)
    enfant = muter(parent, rng, proba=0.1, force=0.2)
    assert 0.05 < np.mean(enfant != 0) < 0.15
    assert np.array_equal(parent, np.zeros(10_000))  # le parent n'est pas modifié


def test_introduction_des_predateurs_et_reproductibilite():
    """Les 2 050 premiers pas (graine 42) redonnent exactement les lignes de resultats/stats.csv."""
    with open(os.path.join(RESULTATS, "stats.csv"), encoding="utf-8") as f:
        reference = {int(r["t"]): r for r in csv.DictReader(f)}
    eco = Ecosysteme()
    assert eco.preds.n == 0
    controles = {500, 2050}
    while eco.t < 2050:
        eco.pas()
        if eco.t in controles:
            s, r = ligne_stats(eco), reference[eco.t]
            for cle in ("proies", "predateurs", "graines_sol", "naissances_proies"):
                assert s[cle] == int(r[cle]), (eco.t, cle)
    assert eco.preds.n == C.PREDATEUR["n_initial"]
    assert eco.proies.n <= C.PROIE["n_max"]
    assert eco.graine_active.sum() <= C.GRAINES_MAX


def test_sauver_puis_charger(tmp_path):
    eco = Ecosysteme()
    for _ in range(100):
        eco.pas()
    chemin = tmp_path / "etat.npz"
    eco.sauver(chemin)
    copie = Ecosysteme.charger(chemin)
    assert copie.t == eco.t == 100
    assert copie.proies.n == eco.proies.n
    np.testing.assert_array_equal(copie.proies.genomes, eco.proies.genomes)
    np.testing.assert_array_equal(copie.graine_active, eco.graine_active)


def test_reflexes_de_l_etat_final():
    """Après 60 000 pas, les proies fuient et les prédateurs poursuivent (valeurs documentées)."""
    eco = Ecosysteme.charger(os.path.join(RESULTATS, "etat_final.npz"))
    m = mesurer(eco)
    assert eco.t == 60_000
    assert m["proie_fuite"] == pytest.approx(-0.64, abs=0.01)
    assert m["pred_poursuite"] == pytest.approx(0.40, abs=0.01)

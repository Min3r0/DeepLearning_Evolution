"""Tests de l'étape 5 : monde à saisons, témoins, réseau récurrent, PPO récurrent."""
import os

import numpy as np
import pytest
import torch

import config_memoire as M
from environnement import Mondes
from ppo_memoire import entrainer_agent
from reseaux_memoire import ActeurCritiqueRecurrent
from saisons import MondesFenetre, MondesOracle, MondesSaisons, est_nuit

C = M.C
K = M.NB_GRAINES_OASIS


def immobile(n):
    return np.zeros((n, 2))


def test_dimensions_des_observations():
    for classe, n in ((MondesSaisons, M.N_ENTREES), (MondesOracle, M.N_ENTREES_ORACLE),
                      (MondesFenetre, M.K_FENETRE * M.N_ENTREES)):
        env = classe(3)
        obs = env.reinitialiser()
        assert obs.shape == (3, n) and obs.dtype == np.float32
    assert M.N_ENTREES == 29 and M.NB_SAISONS == 4


def test_le_jour_les_capteurs_sont_ceux_de_l_etape_3():
    env = MondesSaisons(4)
    obs = env.reinitialiser()
    assert np.allclose(obs[:, :C.N_ENTREES], Mondes.observer(env)) and np.all(obs[:, -1] == 1)


def test_cycle_jour_nuit():
    assert [bool(est_nuit(t)) for t in (0, 59, 60, 99, 100, 159, 160)] == [False, False, True, True, False, False, True]
    assert est_nuit(np.arange(C.DUREE_EPISODE)).sum() == C.DUREE_EPISODE * M.DUREE_NUIT // M.CYCLE_JOUR


def test_la_nuit_les_graines_sont_invisibles_mais_pas_le_reste():
    env, oracle = MondesSaisons(1, predateurs=False), MondesOracle(1, predateurs=False)
    env.reinitialiser(); oracle.reinitialiser()
    for e in (env, oracle):                       # une graine juste devant, un rocher loin : on regarde le canal graine
        e.t[:] = 70
        e.graines[0, 0] = e.pos[0] + 50 * np.array([np.cos(e.angle[0]), np.sin(e.angle[0])])
    o, o_oracle = env.observer(), oracle.observer()
    assert np.all(o[0, :9] == 0) and o_oracle[0, :9].max() > 0.6        # la nuit : invisible (sauf pour l'oracle)
    assert np.allclose(o[0, 9:28], o_oracle[0, 9:28])                    # obstacles, prédateurs, énergie : inchangés
    assert o[0, -1] == 0 and o_oracle[0, -1] == 0                       # lumière éteinte
    env.t[:] = 10
    assert env.observer()[0, :9].max() > 0.6                             # le jour : visible


def test_placement_de_l_oasis_et_des_graines():
    env = MondesSaisons(64)
    env.reinitialiser()
    o = env.oasis
    assert np.all(o >= M.MARGE_OASIS) and np.all(o <= C.LARGEUR - M.MARGE_OASIS)
    d = np.linalg.norm(env.graines[:, :K] - o[:, None], axis=2)
    assert np.all(d <= M.RAYON_OASIS + 1e-9)
    assert env.graines.shape == (64, K + M.NB_GRAINES_SAUVAGES, 2)
    for cx, cy, cr in C.ROCHERS:                                        # aucune graine dans un rocher
        assert np.all(np.linalg.norm(env.graines - [cx, cy], axis=2) > cr)


def test_a_chaque_saison_l_oasis_demenage():
    env = MondesSaisons(3, predateurs=False)
    env.reinitialiser()
    sauvages = env.graines[:, K:].copy()
    oasis = [env.oasis.copy()]
    for t in range(1, C.DUREE_EPISODE):
        env.energie[:] = 1.0                                             # personne ne meurt de faim
        env.pas(immobile(3))
        if t % M.DUREE_SAISON == 0:
            assert np.all(np.linalg.norm(env.oasis - oasis[-1], axis=1) > M.ECART_OASIS)
            d = np.linalg.norm(env.graines[:, :K] - env.oasis[:, None], axis=2)
            assert np.all(d <= M.RAYON_OASIS + 1e-9)                      # les graines ont suivi l'oasis
            oasis.append(env.oasis.copy())
        else:
            assert np.allclose(env.oasis, oasis[-1])
    assert len(oasis) == M.NB_SAISONS
    assert np.allclose(env.graines[:, K:], sauvages)                     # les graines sauvages ne fanent pas


def test_une_graine_mangee_repousse_dans_l_oasis():
    env = MondesSaisons(1, predateurs=False)
    env.reinitialiser()
    env.graines[0, 0] = env.pos[0] + [np.cos(env.angle[0]), np.sin(env.angle[0])] * np.array(C.PROIE["vitesse_max"])
    _, r, _, infos = env.pas(np.array([[0.0, 1.0]]))
    assert r[0] >= C.RECOMPENSE_GRAINE and infos["graines"][0] >= 1 and not infos["nuit"][0]
    assert np.linalg.norm(env.graines[0, 0] - env.oasis[0]) <= M.RAYON_OASIS


def test_mondes_reproductibles():
    a, b = MondesSaisons(3, rng=np.random.default_rng(7)), MondesSaisons(3, rng=np.random.default_rng(7))
    assert np.allclose(a.reinitialiser(), b.reinitialiser()) and np.allclose(a.oasis, b.oasis)


def test_fenetre_empile_les_dernieres_observations():
    env = MondesFenetre(2, predateurs=False)
    o0 = env.reinitialiser().reshape(2, M.K_FENETRE, M.N_ENTREES)
    assert np.allclose(o0, o0[:, -1:])                                   # début : la pile est remplie de o0
    o1 = env.pas(np.array([[0.0, 1.0], [0.5, 1.0]]))[0].reshape(2, M.K_FENETRE, M.N_ENTREES)
    o2 = env.pas(np.array([[0.0, 1.0], [0.5, 1.0]]))[0].reshape(2, M.K_FENETRE, M.N_ENTREES)
    assert np.allclose(o2[:, -2], o1[:, -1]) and np.allclose(o2[:, -3], o0[:, -1])
    assert not np.allclose(o2[:, -1], o1[:, -1])


@pytest.mark.parametrize("cellule", M.CELLULES)
def test_reseau_recurrent_formes_et_remise_a_zero(cellule):
    torch.manual_seed(0)
    ac = ActeurCritiqueRecurrent(cellule=cellule)
    assert ac.taille_etat == (2 if cellule == "lstm" else 1) * M.N_CACHES
    obs = torch.rand(5, M.N_ENTREES)
    etat = torch.randn(5, ac.taille_etat)
    lg, v, e = ac.pas(obs, etat, torch.zeros(5))
    assert lg.shape == (5, C.N_ACTIONS) and v.shape == (5,) and e.shape == etat.shape
    # debut = 1 : l'ancien état est oublié, comme si l'on partait d'une mémoire vide
    lg1, _, _ = ac.pas(obs, etat, torch.ones(5))
    lg0, _, _ = ac.pas(obs, ac.etat_initial(5), torch.zeros(5))
    assert torch.allclose(lg1, lg0)


def test_derouler_equivaut_a_des_pas_successifs():
    torch.manual_seed(0)
    ac = ActeurCritiqueRecurrent()
    obs, debuts = torch.rand(6, 3, M.N_ENTREES), torch.zeros(6, 3)
    debuts[3, 1] = 1
    lg, v, e = ac.derouler(obs, ac.etat_initial(3), debuts)
    etat = ac.etat_initial(3)
    for t in range(6):
        lg_t, v_t, etat = ac.pas(obs[t], etat, debuts[t])
        assert torch.allclose(lg[t], lg_t) and torch.allclose(v[t], v_t)


def test_la_memoire_transporte_le_passe():
    """Même observation présente, passés différents -> décisions différentes (impossible pour un MLP) ;
    et le gradient de la dernière sortie remonte jusqu'à la première observation (BPTT)."""
    torch.manual_seed(0)
    ac = ActeurCritiqueRecurrent()
    passe = torch.rand(10, 2, M.N_ENTREES, requires_grad=True)
    present = torch.rand(1, 1, M.N_ENTREES).expand(1, 2, M.N_ENTREES)
    lg, v, _ = ac.derouler(torch.cat([passe, present]), ac.etat_initial(2), torch.zeros(11, 2))
    assert not torch.allclose(lg[-1, 0], lg[-1, 1])
    v[-1].sum().backward()
    assert passe.grad[0].abs().sum() > 0


def test_entrainement_recurrent_reproductible_et_journal():
    h = dict(n_mondes=4, pas_collecte=32, longueur_sequence=8, taille_minilot=32, epoques=1)
    r1 = entrainer_agent("gru", 4 * 32 * 9, h=h, verbeux=False)
    r2 = entrainer_agent("gru", 4 * 32 * 9, h=h, verbeux=False)
    assert len(r1[2]) == 9
    for p1, p2 in zip(r1[0].parameters(), r2[0].parameters()):
        assert torch.equal(p1, p2)


@pytest.mark.parametrize("agent", ["lstm", "fenetre", "oracle", "mlp"])
def test_tous_les_agents_s_entrainent(agent):
    h = dict(n_mondes=2, pas_collecte=32, longueur_sequence=8, taille_minilot=32, epoques=1)
    ac, _, majs = entrainer_agent(agent, 2 * 32 * 2, h=h, verbeux=False)
    assert len(majs) == 2 and np.isfinite(majs[-1]["acteur"])


def test_evaluation_jour_nuit_coherente():
    from evaluation_memoire import evaluer, fabrique_hasard
    for r in evaluer(fabrique_hasard(), n_episodes=6):
        assert r["graines_jour"] + r["graines_nuit"] == r["graines"]
        assert sum(r[f"graines_s{k}"] for k in range(1, M.NB_SAISONS + 1)) == r["graines"]


def test_amnesie_efface_la_memoire_a_la_tombee_de_la_nuit():
    from evaluation_memoire import fabrique_recurrente
    torch.manual_seed(0)
    ac = ActeurCritiqueRecurrent()
    env = MondesSaisons(2)
    obs = env.reinitialiser()
    normal, amnesique = [], []
    agir_n = fabrique_recurrente(ac, memoire=normal)(2)
    agir_a = fabrique_recurrente(ac, amnesie=True, memoire=amnesique)(2)
    for _ in range(M.CYCLE_JOUR - M.DUREE_NUIT + 1):
        agir_n(obs, env); agir_a(obs, env)
        obs = env.pas(np.zeros((2, 2)))[0]
    assert np.allclose(normal[59]["h"], amnesique[59]["h"])              # identiques jusqu'au crépuscule…
    assert not np.allclose(normal[60]["h"], amnesique[60]["h"])          # … puis la mémoire est effacée
    _, _, h_vide = ac.pas(torch.as_tensor(normal[60]["obs"]), ac.etat_initial(2), torch.zeros(2))
    assert np.allclose(amnesique[60]["h"], h_vide.detach().numpy(), atol=1e-6)


@pytest.mark.skipif(not os.path.exists(os.path.join(M.RESULTATS, "ppo_lstm.pt"))
                    or not os.path.exists(os.path.join(M.RESULTATS, "ppo_mlp.pt")), reason="agents non entraînés")
def test_la_memoire_du_lstm_sert():
    """Résultat principal de l'étape 5, sur les 200 épisodes de test : le LSTM mange plus que le MLP sans mémoire,
    et perd cet avantage si l'on efface sa mémoire à chaque tombée de la nuit."""
    from evaluation_memoire import charger, evaluer, fabrique_recurrente, fabrique_sans_memoire, resume
    lstm, mlp = charger("lstm"), charger("mlp")
    s_lstm = resume(evaluer(fabrique_recurrente(lstm)))
    s_amn = resume(evaluer(fabrique_recurrente(lstm, amnesie=True)))
    s_mlp = resume(evaluer(fabrique_sans_memoire(mlp)))
    assert s_lstm["graines"] > s_mlp["graines"] + 1
    assert s_lstm["graines"] > s_amn["graines"] + 1
    assert s_lstm["graines_nuit"] > s_amn["graines_nuit"]

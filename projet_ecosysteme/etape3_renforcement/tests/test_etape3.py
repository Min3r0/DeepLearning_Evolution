"""Tests de l'étape 3 : environnement (perception, récompenses, fins d'épisode) et DQN."""
import os

import numpy as np
import pytest
import torch

import config as C
from dqn import MemoireRejeu, entrainer, epsilon, perte_dqn
from environnement import Mondes, actions_discretes, charger_cerveaux_etape2, intersection_cercles
from evaluation import evaluer, politique_hasard, politique_neuroevolution, resume
from reseaux import ActeurCritique, ReseauQ

ETAPE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_cerveaux_etape2_extraits():
    preds, proies = charger_cerveaux_etape2()
    # mêmes tailles qu'à l'étape 2 : prédateur 15 -> 12 -> 2 (218 poids), proie 28 -> 12 -> 2 (374 poids)
    assert preds.shape == (36, 218) and proies.shape == (37, 374)


def test_intersection_rayon_cercle():
    # un rayon part de (0,0) vers +x ; un cercle de rayon 1 centré en (5,0) est touché à la distance 4
    d = intersection_cercles(np.zeros((1, 1, 2)), np.array([[[[1.0, 0.0], [0.0, 1.0]]]]),
                             np.array([[[5.0, 0.0]]]), np.array([1.0]))
    assert d.shape == (1, 1, 2)
    assert d[0, 0, 0] == pytest.approx(4.0) and np.isinf(d[0, 0, 1])


def test_observation_et_actions():
    env = Mondes(4)
    obs = env.reinitialiser()
    assert obs.shape == (4, C.N_ENTREES) == (4, 28)
    assert np.all((obs >= 0) & (obs <= 1))
    assert obs[:, -1] == pytest.approx(C.PROIE["energie_initiale"] / C.PROIE["energie_max"])
    a = actions_discretes([0, 5])
    assert a.tolist() == [[-1.0, 0.3], [1.0, 1.0]]


def test_graine_mangee_recompense_et_repousse():
    env = Mondes(1, predateurs=False)
    env.reinitialiser()
    env.angle[0] = 0.0
    env.graines[0, 0] = env.pos[0] + [C.PROIE["vitesse_max"], 0]     # une graine juste devant
    energie = env.energie[0]
    obs, r, fini, infos = env.pas(np.array([[0.0, 1.0]]))
    assert r[0] >= C.RECOMPENSE_GRAINE and infos["graines"][0] >= 1
    assert env.energie[0] > energie
    assert np.linalg.norm(env.graines[0, 0] - env.pos[0]) > C.PROIE["rayon"]   # elle a repoussé ailleurs


def test_capture_par_un_predateur_est_terminale():
    env = Mondes(1)
    env.reinitialiser()
    env.pos_pred[0, 0] = env.pos[0]
    obs, r, fini, infos = env.pas(np.array([[0.0, 0.0]]))
    assert fini[0] and infos["terminal"][0] and infos["cause"][0] == 1
    assert r[0] <= C.PENALITE_MORT + 1
    assert env.t[0] == 0                                     # le monde a été remis à zéro


def test_limite_de_temps_est_tronquee_pas_terminale():
    env = Mondes(1, predateurs=False)
    env.reinitialiser()
    env.t[0] = C.DUREE_EPISODE - 1
    env.energie[0] = 1.0
    _, _, fini, infos = env.pas(np.array([[0.0, 0.0]]))
    assert fini[0] and infos["tronque"][0] and not infos["terminal"][0]


def test_reseaux_formes():
    x = torch.rand(5, C.N_ENTREES)
    assert ReseauQ()(x).shape == (5, C.N_ACTIONS)
    ac = ActeurCritique()
    assert ac.valeur(x).shape == (5,)
    p = ac.distribution(x).probs
    assert torch.allclose(p.sum(1), torch.ones(5))
    assert p.max() < 0.25                                    # politique initiale presque uniforme (1/6)


def test_epsilon_decroit_lineairement():
    h = C.DQN
    assert epsilon(0) == h["eps_debut"]
    assert epsilon(h["eps_duree"] // 2) == pytest.approx((h["eps_debut"] + h["eps_fin"]) / 2)
    assert epsilon(10 * h["eps_duree"]) == pytest.approx(h["eps_fin"])


def test_une_descente_de_gradient_rapproche_q_de_la_cible():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    q = ReseauQ(); cible = ReseauQ(); cible.load_state_dict(q.state_dict())
    m = MemoireRejeu(256, C.N_ENTREES, rng)
    m.ajouter(rng.random((256, C.N_ENTREES)), rng.integers(0, 6, 256), np.ones(256),
              rng.random((256, C.N_ENTREES)), np.ones(256))      # transitions terminales : cible = r = 1
    lot = m.tirer(256)
    opt = torch.optim.Adam(q.parameters(), lr=1e-2)
    avant, _ = perte_dqn(q, cible, lot, 0.99)
    for _ in range(20):
        perte, _ = perte_dqn(q, cible, lot, 0.99)
        opt.zero_grad(); perte.backward(); opt.step()
    apres, _ = perte_dqn(q, cible, lot, 0.99)
    assert apres.item() < avant.item() / 4


def test_entrainement_dqn_reproductible():
    """Graine 42 : deux entraînements courts identiques donnent exactement les mêmes poids."""
    h = dict(debut_apprentissage=500)
    r1, ep1, _ = entrainer(2000, h=h, verbeux=False)
    r2, ep2, _ = entrainer(2000, h=h, verbeux=False)
    for p1, p2 in zip(r1.parameters(), r2.parameters()):
        assert torch.equal(p1, p2)
    assert [e["graines"] for e in ep1] == [e["graines"] for e in ep2]


def test_evaluation_de_reference():
    """Les 50 épisodes de test sont identiques d'une méthode à l'autre ; l'évolution bat le hasard."""
    hasard = resume(evaluer(politique_hasard(), n_episodes=20))
    neuro = resume(evaluer(politique_neuroevolution(20), n_episodes=20))
    assert neuro["graines"] > hasard["graines"] + 3


@pytest.mark.skipif(not os.path.exists(os.path.join(ETAPE, "resultats", "dqn.pt")), reason="modèle non entraîné")
def test_dqn_entraine_bat_la_neuroevolution():
    from dqn import politique_dqn
    q = ReseauQ(); q.load_state_dict(torch.load(os.path.join(ETAPE, "resultats", "dqn.pt")))
    dqn = resume(evaluer(politique_dqn(q)))
    neuro = resume(evaluer(politique_neuroevolution()))
    assert dqn["graines"] > neuro["graines"]


# ====================================================================== PPO
from ppo import avantages_gae, perte_ppo  # noqa: E402
from ppo import entrainer as entrainer_ppo  # noqa: E402


def test_gae_cas_simples():
    # λ = 1 : l'avantage est le retour actualisé moins la valeur (Monte-Carlo)
    r = np.array([[1.0], [0.0], [2.0]]); v = np.zeros((3, 1)); fin = np.zeros((3, 1))
    A, ret = avantages_gae(r, v, np.array([0.0]), fin, gamma=0.5, lam=1.0)
    assert A[:, 0] == pytest.approx([1 + 0.5 * 0 + 0.25 * 2, 0 + 0.5 * 2, 2])
    # λ = 0 : l'avantage est l'erreur de différence temporelle δ = r + γ V(s') - V(s)
    v = np.array([[1.0], [2.0], [3.0]])
    A, ret = avantages_gae(r, v, np.array([4.0]), fin, gamma=0.5, lam=0.0)
    assert A[:, 0] == pytest.approx([1 + 1 - 1, 0 + 1.5 - 2, 2 + 2 - 3])
    assert ret == pytest.approx(A + v)
    # une fin d'épisode coupe le bootstrap
    fin = np.array([[1.0], [0.0], [0.0]])
    A, _ = avantages_gae(r, np.zeros((3, 1)), np.array([0.0]), fin, gamma=0.5, lam=1.0)
    assert A[0, 0] == pytest.approx(1.0)


def test_perte_ppo_clip_coupe_le_gradient():
    """Si la politique a déjà beaucoup changé dans le bon sens (ratio > 1 + ε quand A > 0,
    ratio < 1 - ε quand A < 0), le terme clippé ne pousse plus : le gradient de l'acteur est nul."""
    torch.manual_seed(0)
    ac = ActeurCritique()
    obs = torch.rand(8, C.N_ENTREES)
    actions = torch.zeros(8, dtype=torch.long)
    with torch.no_grad():
        logp = ac.distribution(obs).log_prob(actions)
    A = torch.linspace(1, 2, 8)          # une fois normalisés : 4 avantages négatifs puis 4 positifs
    h = dict(C.PPO, coef_valeur=0.0, coef_entropie=0.0)
    _, m = perte_ppo(ac, obs, actions, logp, A, torch.zeros(8), h)
    assert m["fraction_clip"] == 0                                  # ratio = 1 au départ
    ac.zero_grad()
    decalage = torch.tensor([1.0] * 4 + [-1.0] * 4)                 # ratio = 1/e ≈ 0,37 puis e ≈ 2,7
    perte, m = perte_ppo(ac, obs, actions, logp + decalage, A, torch.zeros(8), h)
    perte.backward()
    assert m["fraction_clip"] == 1
    assert all(p.grad is None or torch.all(p.grad == 0) for p in ac.acteur.parameters())


def test_entrainement_ppo_reproductible():
    h = dict(n_mondes=4, pas_collecte=32, taille_minilot=64, epoques=2)
    a1, ep1, m1 = entrainer_ppo(1024, h=h, verbeux=False)
    a2, ep2, m2 = entrainer_ppo(1024, h=h, verbeux=False)
    for p1, p2 in zip(a1.parameters(), a2.parameters()):
        assert torch.equal(p1, p2)
    assert len(m1) == 1024 // (4 * 32)


@pytest.mark.skipif(not os.path.exists(os.path.join(ETAPE, "resultats", "ppo.pt")), reason="modèle non entraîné")
def test_ppo_entraine_bat_dqn():
    from dqn import politique_dqn
    from ppo import politique_ppo
    ac = ActeurCritique(); ac.load_state_dict(torch.load(os.path.join(ETAPE, "resultats", "ppo.pt")))
    q = ReseauQ(); q.load_state_dict(torch.load(os.path.join(ETAPE, "resultats", "dqn.pt")))
    assert resume(evaluer(politique_ppo(ac)))["graines"] > resume(evaluer(politique_dqn(q)))["graines"]

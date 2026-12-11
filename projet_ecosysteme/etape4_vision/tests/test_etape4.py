"""Tests de l'étape 4 : image égocentrique, réseau convolutif, réutilisation de PPO."""
import os

import numpy as np
import pytest
import torch

import config_vision as V
from environnement import Mondes
from ppo import perte_ppo
from ppo_vision import entrainer_vision
from reseaux_vision import ActeurCritiqueCNN, EncodeurCNN, nombre_de_poids, sortie_conv
from vision import MondesVision, grille_egocentrique, intensite

C = V.C
N = V.TAILLE_IMAGE


def monde_vide(angle=0.0, pos=(450.0, 450.0)):
    """Un monde sans graine visible ni prédateur, la proie au centre de l'arène."""
    env = MondesVision(1)
    env.reinitialiser()
    env.pos[0], env.angle[0] = pos, angle
    env.graines[0] = [5000.0, 5000.0]                     # toutes les graines très loin
    env.pos_pred[0] = [5000.0, 5000.0]
    env.rochers = np.array([[5000.0, 5000.0, 1.0]])
    return env


def test_dimensions_de_l_observation():
    env = MondesVision(3)
    obs = env.reinitialiser()
    assert obs.shape == (3, V.N_ENTREES_VISION) == (3, 3 * 32 * 32 + 1)
    assert obs.dtype == np.float32 and np.all((obs >= 0) & (obs <= 1))
    assert env.image.shape == (3, 3, N, N)
    assert obs[:, -1] == pytest.approx(C.PROIE["energie_initiale"] / C.PROIE["energie_max"])


def test_grille_centree_et_orientee():
    g = grille_egocentrique()
    assert g.shape == (N, N, 2)
    assert g[0, :, 0].min() > 0 and g[-1, :, 0].max() < 0      # ligne 0 = devant, dernière ligne = derrière
    assert g[:, 0, 1].max() < 0 and g[:, -1, 1].min() > 0      # colonne 0 = gauche, dernière colonne = droite
    assert np.abs(g).max() == pytest.approx(V.COTE_VUE / 2 - V.TAILLE_PIXEL / 2)


def test_intensite_anticrenelee():
    assert intensite(np.array([-3.0, 0.0, V.TAILLE_PIXEL / 2, V.TAILLE_PIXEL, 50.0])).tolist() == [1, 1, 0.5, 0, 0]


@pytest.mark.parametrize("angle", [0.0, 1.0, np.pi / 2, 3.0])
def test_la_vue_tourne_avec_la_proie(angle):
    """Une graine 100 unités DEVANT la proie apparaît en haut au centre, quelle que soit l'orientation ;
    un prédateur 100 unités à sa DROITE apparaît au milieu à droite."""
    env = monde_vide(angle)
    u = np.array([np.cos(angle), np.sin(angle)])
    droite = np.array([-np.sin(angle), np.cos(angle)])
    env.graines[0, 0] = env.pos[0] + 100 * u
    env.pos_pred[0, 0] = env.pos[0] + 100 * droite
    env.observer()
    i, j = np.unravel_index(env.image[0, 0].argmax(), (N, N))
    assert i < N // 2 - 5 and abs(j - (N / 2 - 0.5)) <= 1
    i, j = np.unravel_index(env.image[0, 2].argmax(), (N, N))
    assert abs(i - (N / 2 - 0.5)) <= 1 and j > N // 2 + 5
    assert env.image[0, 1].max() == 0                         # aucun obstacle en vue


def test_les_murs_sont_des_obstacles():
    env = monde_vide(angle=0.0, pos=(C.LARGEUR - 50.0, 450.0))    # proie à 50 unités du mur de droite, face à lui
    env.observer()
    obstacles = env.image[0, 1]
    assert obstacles[0].min() == 1                           # le haut de l'image (devant, à > 100 unités) est du mur
    assert obstacles[-1].max() == 0                          # derrière elle : rien


def test_meme_monde_que_l_etape_3():
    """Mêmes graines aléatoires et mêmes actions -> exactement les mêmes trajectoires et récompenses :
    seule l'observation diffère."""
    a, b = Mondes(4, rng=np.random.default_rng(7)), MondesVision(4, rng=np.random.default_rng(7))
    a.reinitialiser(); b.reinitialiser()
    actions = np.random.default_rng(0).uniform([-1, 0], [1, 1], (200, 4, 2))
    for act in actions:
        _, ra, fa, ia = a.pas(act)
        _, rb, fb, ib = b.pas(act)
        assert np.array_equal(ra, rb) and np.array_equal(fa, fb)
    assert np.array_equal(a.pos, b.pos) and np.array_equal(ia["graines"], ib["graines"])


def test_architecture_du_cnn():
    assert sortie_conv(32, 4, 2) == 15 and sortie_conv(15, 3, 2) == 7 and sortie_conv(7, 3, 1) == 5
    enc = EncodeurCNN()
    assert enc.n_conv == 32 * 5 * 5
    ac = ActeurCritiqueCNN()
    obs = torch.rand(5, V.N_ENTREES_VISION)
    assert enc(obs).shape == (5, V.CNN["n_dense"])
    assert ac.distribution(obs).probs.shape == (5, C.N_ACTIONS) and ac.valeur(obs).shape == (5,)
    # au départ, la politique est presque uniforme (initialisation de la dernière couche de l'acteur)
    assert ac.distribution(obs).probs.max() < 1 / C.N_ACTIONS + 0.02
    # le CNN a ~3,4 fois moins de poids qu'un MLP de même profondeur sur les pixels
    from reseaux import ActeurCritique
    assert nombre_de_poids(ac) < nombre_de_poids(ActeurCritique(n_entree=V.N_ENTREES_VISION)) / 3


def test_convolution_equivariante_par_translation():
    """Décaler l'image décale les cartes de la première convolution, sans les changer :
    c'est le partage des poids (un même filtre appliqué partout)."""
    conv = EncodeurCNN().convolutions[0]
    x = torch.zeros(1, 3, N, N)
    x[0, 0, 10, 10] = 1.0                                  # une « graine » d'un pixel
    y = conv(x)
    x2 = torch.roll(x, shifts=(4, 6), dims=(2, 3))          # décalée de 4 lignes et 6 colonnes (pas de 2 -> 2 et 3)
    y2 = conv(x2)
    assert torch.allclose(torch.roll(y, shifts=(2, 3), dims=(2, 3))[..., 4:, 4:], y2[..., 4:, 4:], atol=1e-6)


def test_le_gradient_atteint_les_filtres():
    """La perte de PPO (étape 3) se rétropropage jusqu'aux filtres de la première convolution."""
    torch.manual_seed(0)
    ac = ActeurCritiqueCNN()
    obs = torch.rand(32, V.N_ENTREES_VISION)
    with torch.no_grad():
        a = ac.distribution(obs).sample()
        logp = ac.distribution(obs).log_prob(a)
    perte, _ = perte_ppo(ac, obs, a, logp, torch.randn(32), torch.randn(32), V.PPO)
    perte.backward()
    filtres = ac.encodeur.convolutions[0].weight
    assert filtres.grad is not None and filtres.grad.abs().sum() > 0


@pytest.mark.parametrize("reseau", ["cnn", "mlp"])
def test_entrainement_reproductible(reseau):
    h = dict(n_mondes=4, pas_collecte=32, taille_minilot=64, epoques=2)
    a1, _, m1 = entrainer_vision(reseau, 256, h=h, verbeux=False)
    a2, _, m2 = entrainer_vision(reseau, 256, h=h, verbeux=False)
    for p1, p2 in zip(a1.parameters(), a2.parameters()):
        assert torch.equal(p1, p2)
    assert len(m1) == 256 // (4 * 32)


def test_temoin_capteurs_tout_autour():
    """Le témoin garde les 28 capteurs de l'étape 3, avec 9 rayons régulièrement répartis sur 360°."""
    from temoin_360 import MondesCapteurs360
    env = MondesCapteurs360(2)
    assert env.reinitialiser().shape == (2, C.N_ENTREES)
    ecarts = np.degrees(np.diff(np.r_[env.offsets, env.offsets[0] + 2 * np.pi]))
    assert np.allclose(ecarts, 40)


@pytest.mark.skipif(not os.path.exists(os.path.join(V.RESULTATS, "ppo_cnn.pt")), reason="modèle non entraîné")
def test_cnn_entraine_bat_les_capteurs_de_l_etape_3():
    """Sur 10 épisodes de test identiques, l'agent qui voit en pixels mange plus que l'agent à capteurs."""
    from evaluation import evaluer, resume
    from evaluation_vision import charger
    from ppo import politique_ppo
    from reseaux import ActeurCritique
    ac3 = ActeurCritique(); ac3.load_state_dict(torch.load(V.MODELE_ETAPE3))
    capteurs = resume(evaluer(politique_ppo(ac3), n_episodes=10))["graines"]
    pixels = resume(evaluer(politique_ppo(charger("cnn")), n_episodes=10, classe_mondes=MondesVision))["graines"]
    assert pixels > capteurs + 5

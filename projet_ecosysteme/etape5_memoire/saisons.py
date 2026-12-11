"""
Le monde de l'étape 5 : des saisons (l'oasis change de place) et des nuits (les graines deviennent invisibles).

    env = MondesSaisons(16)
    obs = env.reinitialiser()            # (16, 29) = 28 capteurs de l'étape 3 + lumière (1 le jour, 0 la nuit)
    obs, r, fini, infos = env.pas(actions)

MondesSaisons HÉRITE des mondes de l'étape 3 : physique, prédateurs évolués, récompenses (+1 par graine,
-5 à la mort), fins d'épisode et capteurs sont exactement les mêmes. Ce qui change :
  - placer_graines()  : en début d'épisode, on tire une oasis ; ses graines y poussent ;
  - repousser()       : une graine mangée repousse dans l'oasis de la saison (ou n'importe où si elle est sauvage) ;
  - pas()             : tous les 250 pas, la saison change -> les graines fanent, une nouvelle oasis fleurit ailleurs ;
  - observer()        : la nuit, le canal « graine » des 9 rayons est éteint ; on ajoute la lumière.

Rangement des graines (N_GRAINES = 16 emplacements par monde) :
    0 … 11   graines de l'oasis (elles « déménagent » à chaque saison)
    12 … 15  graines sauvages (partout, toute l'année)

Deux variantes pour les témoins :
    MondesFenetre : l'observation est la pile des K = 4 dernières observations (mémoire courte)
    MondesOracle  : la proie voit les graines même la nuit (rien à retenir : borne haute)
"""
import numpy as np

import config_memoire as M
from environnement import Mondes

C = M.C
NB_RAYONS = C.PROIE["nb_rayons"]


def est_nuit(t):
    """t (pas écoulés depuis le début de l'épisode) -> True la nuit (les 40 derniers pas de chaque cycle de 100)."""
    return np.asarray(t) % M.CYCLE_JOUR >= M.CYCLE_JOUR - M.DUREE_NUIT


class MondesSaisons(Mondes):
    """Les mondes de l'étape 3, avec une oasis qui change de place à chaque saison et des nuits."""

    N_GRAINES = M.NB_GRAINES_OASIS + M.NB_GRAINES_SAUVAGES
    VOIT_LA_NUIT = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.oasis = np.zeros((self.B, 2))                   # centre de l'oasis de la saison, dans chaque monde

    # -------------------------------------------------------------- temps
    @property
    def saison(self):
        """Indice de la saison en cours (0, 1, 2, 3) de chaque monde."""
        return self.t // M.DUREE_SAISON

    @property
    def nuit(self):
        """(B,) booléens : fait-il nuit dans chaque monde ?"""
        return est_nuit(self.t)

    # -------------------------------------------------------------- placement
    def tirer_oasis(self, n, loin_de=None):
        """n centres d'oasis (n, 2), loin des murs ; à plus de ECART_OASIS de loin_de (n, 2) s'il est donné."""
        res = np.zeros((n, 2))
        a_tirer = np.arange(n)
        bas, haut = [M.MARGE_OASIS] * 2, [C.LARGEUR - M.MARGE_OASIS, C.HAUTEUR - M.MARGE_OASIS]
        while len(a_tirer):
            p = self.rng.uniform(bas, haut, (len(a_tirer), 2))
            ok = np.ones(len(a_tirer), dtype=bool)
            if loin_de is not None:
                ok = np.linalg.norm(p - loin_de[a_tirer], axis=1) > M.ECART_OASIS
            res[a_tirer[ok]] = p[ok]
            a_tirer = a_tirer[~ok]
        return res

    def dans_oasis(self, centres):
        """Une position libre (hors des rochers) dans le disque de chaque centre. centres (k, 2) -> (k, 2)
        Tirage uniforme dans un disque : rayon = R·√u (sinon les graines s'entassent au centre)."""
        pos = np.zeros_like(centres)
        a_tirer = np.arange(len(centres))
        m = C.RAYON_GRAINE + 5
        while len(a_tirer):
            k = len(a_tirer)
            r = M.RAYON_OASIS * np.sqrt(self.rng.uniform(0, 1, k))
            a = self.rng.uniform(0, 2 * np.pi, k)
            p = centres[a_tirer] + np.stack([r * np.cos(a), r * np.sin(a)], axis=1)
            d = np.linalg.norm(p[:, None, :] - self.rochers[None, :, :2], axis=2)
            ok = np.all(d > self.rochers[:, 2] + m, axis=1)
            ok &= (p[:, 0] > m) & (p[:, 0] < C.LARGEUR - m) & (p[:, 1] > m) & (p[:, 1] < C.HAUTEUR - m)
            pos[a_tirer[ok]] = p[ok]
            a_tirer = a_tirer[~ok]
        return pos

    def placer_graines(self, idx):
        """Début d'épisode : une oasis tirée au hasard, ses graines, et les graines sauvages."""
        n, K, S = len(idx), M.NB_GRAINES_OASIS, self.N_GRAINES
        self.oasis[idx] = self.tirer_oasis(n)
        g = np.zeros((n, S, 2))
        g[:, :K] = self.dans_oasis(np.repeat(self.oasis[idx], K, axis=0)).reshape(n, K, 2)
        g[:, K:] = self.positions_libres(n * (S - K), C.RAYON_GRAINE).reshape(n, S - K, 2)
        return g

    def repousser(self, b, s):
        """Graine mangée : celle de l'oasis repousse dans l'oasis, une sauvage n'importe où."""
        oasis = s < M.NB_GRAINES_OASIS
        if oasis.any():
            self.graines[b[oasis], s[oasis]] = self.dans_oasis(self.oasis[b[oasis]])
        if (~oasis).any():
            self.graines[b[~oasis], s[~oasis]] = self.positions_libres(int((~oasis).sum()), C.RAYON_GRAINE)

    def changer_saison(self, mondes):
        """Les graines de l'oasis fanent ; une nouvelle oasis fleurit ailleurs (loin de l'ancienne)."""
        K = M.NB_GRAINES_OASIS
        self.oasis[mondes] = self.tirer_oasis(len(mondes), loin_de=self.oasis[mondes])
        self.graines[mondes, :K] = self.dans_oasis(np.repeat(self.oasis[mondes], K, axis=0)).reshape(len(mondes), K, 2)

    # -------------------------------------------------------------- un pas de temps
    def pas(self, actions):
        """Comme à l'étape 3, puis changement de saison pour les mondes qui viennent d'atteindre
        un multiple de 250 pas (les mondes dont l'épisode vient de finir ont déjà été remis à zéro : t = 0)."""
        obs, r, fini, infos = super().pas(actions)
        change = np.flatnonzero((self.t > 0) & (self.t % M.DUREE_SAISON == 0))
        if len(change):
            self.changer_saison(change)
            obs = self.observer()             # la proie voit tout de suite que les graines ont fané
        infos["nuit"] = est_nuit(infos["duree"] - 1)       # le pas qui vient d'être joué était-il de nuit ?
        return obs, r, fini, infos

    # -------------------------------------------------------------- perception
    def observer(self):
        """-> (B, 29) : les 28 capteurs de l'étape 3 (canal « graine » éteint la nuit), puis la lumière."""
        capteurs = super().observer()
        jour = ~self.nuit
        if not self.VOIT_LA_NUIT:
            capteurs[:, :NB_RAYONS] *= jour[:, None]
            self.type_rayons = np.where((self.type_rayons == 1) & ~jour[:, None], 0, self.type_rayons)  # affichage
        return np.concatenate([capteurs, jour[:, None]], axis=1).astype(np.float32)


class MondesOracle(MondesSaisons):
    """Témoin « oracle » : la proie voit les graines même la nuit. Il n'y a rien à retenir :
    c'est la borne haute de ce qu'une mémoire parfaite pourrait apporter (et même un peu plus,
    puisqu'il voit aussi les graines qui repoussent pendant la nuit)."""

    VOIT_LA_NUIT = True


class MondesFenetre(MondesSaisons):
    """Témoin « fenêtre » : l'observation est la pile des K dernières observations (la plus récente à la fin).
    C'est la mémoire des premiers agents Atari (4 images empilées) : courte et de taille fixe.
    Au début d'un épisode, la pile est remplie avec la première observation.

    observer() peut être appelé plusieurs fois dans un même pas (fin d'épisode, changement de saison) :
    on ne fait donc avancer la pile qu'une fois, au début de pas(), avec la dernière observation rendue."""

    def __init__(self, *args, **kwargs):
        self.pile = None
        super().__init__(*args, **kwargs)
        self.pile = np.zeros((self.B, M.K_FENETRE - 1, M.N_ENTREES), dtype=np.float32)   # les K-1 précédentes
        self.a_remplir = np.ones(self.B, dtype=bool)
        self.derniere = np.zeros((self.B, M.N_ENTREES), dtype=np.float32)

    def reinitialiser(self, mondes=None):
        if self.pile is not None:
            self.a_remplir[np.arange(self.B) if mondes is None else mondes] = True
        return super().reinitialiser(mondes)

    def pas(self, actions):
        self.pile = np.roll(self.pile, -1, axis=1)
        self.pile[:, -1] = self.derniere
        return super().pas(actions)

    def observer(self):
        o = super().observer()
        if self.pile is None:
            return o
        self.pile[self.a_remplir] = o[self.a_remplir, None, :]
        self.a_remplir[:] = False
        self.derniere = o
        return np.concatenate([self.pile, o[:, None, :]], axis=1).reshape(self.B, -1)

"""
L'environnement de renforcement : le monde de l'étape 2, vu par UNE proie qui apprend.

Interface classique de l'apprentissage par renforcement (celle de Gymnasium) :

    obs = env.reinitialiser()                        # observation initiale, (B, 28)
    obs, recompense, fini, infos = env.pas(actions)  # actions continues (B, 2) = [rotation, vitesse]

Pour aller plus vite, on simule B mondes INDÉPENDANTS en parallèle (tout est vectorisé avec NumPy,
comme les populations des étapes 1 et 2). Quand l'épisode d'un monde se termine, ce monde est
remis à zéro automatiquement ; son observation finale est rangée dans infos["obs_finale"].

Un pas de temps :
    1. perception  : la proie lance 9 rayons [graine, obstacle, prédateur] + énergie (28 entrées, comme à l'étape 2)
                     chaque prédateur lance 7 rayons [proie, obstacle] + énergie (15 entrées)
    2. décision    : la proie applique l'action reçue ; les prédateurs utilisent leur cerveau ÉVOLUÉ à l'étape 2
    3. mouvement   : rotation puis avance, collisions murs / rochers ; la proie dépense de l'énergie
    4. repas       : graine touchée -> +1 de récompense, +0,4 d'énergie, la graine repousse ailleurs
    5. fin         : proie touchée par un prédateur ou énergie épuisée -> -5 et fin de l'épisode (terminal)
                     DUREE_EPISODE pas atteints -> fin de l'épisode (tronqué : ce n'est pas un échec)
"""
import os

import numpy as np

import config as C

ICI = os.path.dirname(os.path.abspath(__file__))
CAUSES = ["", "prédation", "faim", "temps"]          # infos["cause"] : 0 = pas fini


# ====================================================================== géométrie (vectorisée sur B mondes)
def intersection_cercles(origines, directions, centres, rayons):
    """Distance le long de chaque rayon jusqu'au premier cercle touché (inf sinon).
    origines (B,N,2), directions (B,N,R,2), centres (B,K,2) ou (1,K,2), rayons (K,) -> (B,N,R)
    Même calcul qu'aux étapes 1 et 2 : t = v·d (projection), h² = |v|² - t² (distance au rayon)."""
    B, N, R = directions.shape[:3]
    if centres.shape[1] == 0:
        return np.full((B, N, R), np.inf)
    v = centres[:, None, None, :, :] - origines[:, :, None, None, :]      # (B,N,1,K,2)
    t = np.sum(v * directions[:, :, :, None, :], axis=-1)               # (B,N,R,K)
    h2 = np.sum(v * v, axis=-1) - t ** 2
    r2 = np.asarray(rayons, dtype=float) ** 2
    touche = (t > 0) & (h2 < r2)
    d = np.where(touche, np.maximum(t - np.sqrt(np.clip(r2 - h2, 0, None)), 0), np.inf)
    return d.min(axis=-1)


def distance_murs(pos, directions):
    """pos (B,N,2), directions (B,N,R,2) -> distance jusqu'au bord de l'arène (B,N,R)"""
    px, py = pos[..., 0:1], pos[..., 1:2]
    dx, dy = directions[..., 0], directions[..., 1]
    with np.errstate(divide='ignore', invalid='ignore'):
        tx = np.where(dx > 0, (C.LARGEUR - px) / dx, np.where(dx < 0, -px / dx, np.inf))
        ty = np.where(dy > 0, (C.HAUTEUR - py) / dy, np.where(dy < 0, -py / dy, np.inf))
    return np.minimum(tx, ty)


def proximite(d, portee):
    """Distance -> proximité ∈ [0, 1] : 1 au contact, 0 au-delà de la portée (ou rien en vue)."""
    return np.clip(1 - d / portee, 0, 1)


def directions(angles, offsets):
    """angles (...,) et offsets (R,) -> vecteurs unitaires (..., R, 2)"""
    a = angles[..., None] + offsets
    return np.stack([np.cos(a), np.sin(a)], axis=-1)


# ====================================================================== cerveaux évolués de l'étape 2
def mlp_etape2(genomes, X, n_h):
    """Propagation avant du MLP de l'étape 2 (copie de etape2_predateurs/cerveau.py).
    genomes (N, G), X (N, n_in) -> actions (N, 2) = [rotation ∈ [-1,1], vitesse ∈ [0,1]]"""
    N, n_in = X.shape
    i = 0
    W1 = genomes[:, i:i + n_in * n_h].reshape(N, n_in, n_h); i += n_in * n_h
    b1 = genomes[:, i:i + n_h];                              i += n_h
    W2 = genomes[:, i:i + n_h * 2].reshape(N, n_h, 2);       i += n_h * 2
    b2 = genomes[:, i:i + 2]
    h = np.tanh(np.einsum('ni,nih->nh', X, W1) + b1)
    z = np.einsum('nh,nho->no', h, W2) + b2
    return np.stack([np.tanh(z[:, 0]), 1 / (1 + np.exp(-z[:, 1]))], axis=1)


def charger_cerveaux_etape2(chemin=None):
    """-> (génomes des prédateurs (P, 218), génomes des proies (Q, 374)) de l'écosystème final de l'étape 2."""
    d = np.load(chemin or os.path.join(ICI, C.CERVEAUX_ETAPE2))
    return d["predateurs"], d["proies"]


# ====================================================================== les mondes
class Mondes:
    """B mondes indépendants, une proie apprenante par monde.

    Deux méthodes servent de « points d'extension » pour les étapes suivantes (étape 5 : saisons) :
    placer_graines() choisit où poussent les graines d'un nouvel épisode, repousser() où repousse une graine mangée."""

    N_GRAINES = C.NB_GRAINES

    def __init__(self, n_mondes=1, rng=None, predateurs=True, cerveaux_preds=None):
        self.B = n_mondes
        self.rng = rng if rng is not None else np.random.default_rng(C.GRAINE_ALEATOIRE)
        self.rochers = np.array(C.ROCHERS, dtype=float).reshape(-1, 3)
        self.P = C.NB_PREDATEURS if predateurs else 0
        if cerveaux_preds is None and self.P:
            cerveaux_preds = charger_cerveaux_etape2()[0]
        self.cerveaux_preds = cerveaux_preds
        q, p = C.PROIE, C.PREDATEUR
        self.offsets = np.linspace(-q["champ_vision"] / 2, q["champ_vision"] / 2, q["nb_rayons"])
        self.offsets_pred = np.linspace(-p["champ_vision"] / 2, p["champ_vision"] / 2, p["nb_rayons"])
        B, S, P = self.B, self.N_GRAINES, self.P
        # proie
        self.pos = np.zeros((B, 2))
        self.angle = np.zeros(B)
        self.energie = np.zeros(B)
        self.t = np.zeros(B, dtype=int)
        self.graines_mangees = np.zeros(B, dtype=int)
        self.retour = np.zeros(B)                    # somme des récompenses de l'épisode en cours
        # graines et prédateurs
        self.graines = np.zeros((B, S, 2))
        self.pos_pred = np.zeros((B, P, 2))
        self.angle_pred = np.zeros((B, P))
        self.cerveau_pred = np.zeros((B, P), dtype=int)   # indice du génome utilisé par chaque prédateur
        # pour l'affichage
        self.dist_rayons = np.zeros((B, q["nb_rayons"]))
        self.type_rayons = np.zeros((B, q["nb_rayons"]), dtype=int)   # 0 rien, 1 graine, 2 obstacle, 3 prédateur
        self.actions = np.zeros((B, 2))

    # -------------------------------------------------------------- placement
    def positions_libres(self, k, marge, loin_de=None, distance_min=0.0):
        """k positions hors des rochers (tirage avec rejet), éventuellement loin des points loin_de (k, 2)."""
        pos = np.zeros((k, 2))
        a_tirer = np.arange(k)
        while len(a_tirer):
            p = self.rng.uniform([marge + 5, marge + 5], [C.LARGEUR - marge - 5, C.HAUTEUR - marge - 5],
                                 (len(a_tirer), 2))
            d = np.linalg.norm(p[:, None, :] - self.rochers[None, :, :2], axis=2)
            ok = np.all(d > self.rochers[:, 2] + marge + 5, axis=1)
            if loin_de is not None:
                ok &= np.linalg.norm(p - loin_de[a_tirer], axis=1) > distance_min
            pos[a_tirer[ok]] = p[ok]
            a_tirer = a_tirer[~ok]
        return pos

    def reinitialiser(self, mondes=None):
        """Remet à zéro les mondes indiqués (tous par défaut) et renvoie l'observation de TOUS les mondes."""
        idx = np.arange(self.B) if mondes is None else np.asarray(mondes)
        n = len(idx)
        if n:
            q = C.PROIE
            self.pos[idx] = self.positions_libres(n, q["rayon"])
            self.angle[idx] = self.rng.uniform(0, 2 * np.pi, n)
            self.energie[idx] = q["energie_initiale"]
            self.t[idx] = 0
            self.graines_mangees[idx] = 0
            self.retour[idx] = 0
            self.graines[idx] = self.placer_graines(idx)
            if self.P:
                loin = np.repeat(self.pos[idx], self.P, axis=0)
                self.pos_pred[idx] = self.positions_libres(n * self.P, C.PREDATEUR["rayon"], loin, 300.0
                                                           ).reshape(n, self.P, 2)
                self.angle_pred[idx] = self.rng.uniform(0, 2 * np.pi, (n, self.P))
                self.cerveau_pred[idx] = self.rng.integers(0, len(self.cerveaux_preds), (n, self.P))
        return self.observer()

    def placer_graines(self, idx):
        """Graines d'un nouvel épisode pour les mondes idx -> (n, N_GRAINES, 2) : n'importe où hors des rochers."""
        n = len(idx)
        return self.positions_libres(n * self.N_GRAINES, C.RAYON_GRAINE).reshape(n, self.N_GRAINES, 2)

    def repousser(self, b, s):
        """La graine s du monde b (tableaux d'indices) a été mangée : elle repousse n'importe où."""
        self.graines[b, s] = self.positions_libres(len(b), C.RAYON_GRAINE)

    # -------------------------------------------------------------- perception
    def _obstacles(self, pos, D):
        r = self.rochers[None]
        return np.minimum(intersection_cercles(pos, D, r[..., :2], r[0, :, 2]), distance_murs(pos, D))

    def observer(self):
        """Observation de la proie : [9 x graine, 9 x obstacle, 9 x prédateur, énergie] -> (B, 28).
        Chaque valeur de rayon est une PROXIMITÉ : 1 - distance / portée (0 = rien en vue)."""
        q = C.PROIE
        portee = q["portee"]
        pos = self.pos[:, None, :]
        D = directions(self.angle, self.offsets)[:, None]                         # (B,1,R,2)
        d_obst = self._obstacles(pos, D)[:, 0]
        d_gr = intersection_cercles(pos, D, self.graines, np.full(self.graines.shape[1], C.RAYON_GRAINE))[:, 0]
        d_gr = np.where(d_gr < d_obst, d_gr, np.inf)                              # les rochers cachent
        d_pr = intersection_cercles(pos, D, self.pos_pred, np.full(self.P, C.PREDATEUR["rayon"]))[:, 0]
        d_pr = np.where(d_pr < d_obst, d_pr, np.inf)
        # pour l'affichage : objet le plus proche sur chaque rayon
        d_min = np.minimum(np.minimum(d_obst, portee), np.minimum(d_gr, d_pr))
        self.dist_rayons = d_min
        self.type_rayons = np.select([d_pr <= d_min, d_gr <= d_min, d_obst <= d_min], [3, 1, 2], 0)
        return np.concatenate([proximite(d_gr, portee), proximite(d_obst, portee), proximite(d_pr, portee),
                               (self.energie / q["energie_max"])[:, None]], axis=1)

    def _decision_predateurs(self):
        """Les prédateurs voient la proie et décident avec leur cerveau de l'étape 2 -> (B, P, 2)."""
        p = C.PREDATEUR
        D = directions(self.angle_pred, self.offsets_pred)                         # (B,P,R,2)
        d_obst = self._obstacles(self.pos_pred, D)
        d_proie = intersection_cercles(self.pos_pred, D, self.pos[:, None, :], np.array([C.PROIE["rayon"]]))
        d_proie = np.where(d_proie < d_obst, d_proie, np.inf)
        X = np.concatenate([proximite(d_proie, p["portee"]), proximite(d_obst, p["portee"]), np.full((self.B, self.P, 1), 0.5)], axis=2)
        G = self.cerveaux_preds[self.cerveau_pred.ravel()]
        a = mlp_etape2(G, X.reshape(self.B * self.P, -1), p["nb_caches"])
        return a.reshape(self.B, self.P, 2)

    # -------------------------------------------------------------- mouvement
    def _bouger(self, pos, angle, actions, p):
        """Rotation, avance, collisions (murs puis rochers). pos (...,2), angle (...), actions (...,2)."""
        angle = (angle + actions[..., 0] * p["rotation_max"]) % (2 * np.pi)
        pos = pos + np.stack([np.cos(angle), np.sin(angle)], axis=-1) * (actions[..., 1] * p["vitesse_max"])[..., None]
        r = p["rayon"]
        pos[..., 0] = np.clip(pos[..., 0], r, C.LARGEUR - r)
        pos[..., 1] = np.clip(pos[..., 1], r, C.HAUTEUR - r)
        for (cx, cy, cr) in self.rochers:
            dv = pos - [cx, cy]
            dist = np.linalg.norm(dv, axis=-1, keepdims=True) + 1e-9
            pos = np.where(dist < cr + r, np.array([cx, cy]) + dv / dist * (cr + r), pos)
        return pos, angle

    # -------------------------------------------------------------- un pas de temps
    def pas(self, actions):
        """actions (B, 2) continues = [rotation ∈ [-1,1], vitesse ∈ [0,1]]
        -> obs (B,28), recompenses (B,), fini (B,) bool, infos (dict de tableaux)"""
        q = C.PROIE
        actions = np.asarray(actions, dtype=float)
        actions = np.stack([np.clip(actions[:, 0], -1, 1), np.clip(actions[:, 1], 0, 1)], axis=1)
        self.actions = actions
        # 1-2. décision des prédateurs (avant que la proie bouge : tout le monde décide en même temps)
        if self.P:
            a_pred = self._decision_predateurs()
        # 3. mouvement
        self.pos, self.angle = self._bouger(self.pos, self.angle, actions, q)
        if self.P:
            self.pos_pred, self.angle_pred = self._bouger(self.pos_pred, self.angle_pred, a_pred, C.PREDATEUR)
        self.energie -= q["cout_base"] + q["cout_mouvement"] * actions[:, 1]
        self.t += 1
        recompenses = np.zeros(self.B)
        # 4. repas : graines touchées
        d = np.linalg.norm(self.graines - self.pos[:, None, :], axis=2)            # (B,S)
        mangees = d < q["rayon"] + C.RAYON_GRAINE
        n_mangees = mangees.sum(axis=1)
        if n_mangees.any():
            recompenses += C.RECOMPENSE_GRAINE * n_mangees
            self.graines_mangees += n_mangees
            self.energie = np.minimum(self.energie + q["gain_repas"] * n_mangees, q["energie_max"])
            b, s = np.nonzero(mangees)
            self.repousser(b, s)                                                     # la graine repousse ailleurs
        # 5. fin d'épisode
        cause = np.zeros(self.B, dtype=int)
        if self.P:
            d_pred = np.linalg.norm(self.pos_pred - self.pos[:, None, :], axis=2).min(axis=1)
            cause[d_pred < q["rayon"] + C.PREDATEUR["rayon"]] = 1                   # prédation
        cause[(cause == 0) & (self.energie <= 0)] = 2                               # faim
        terminal = cause > 0
        recompenses[terminal] += C.PENALITE_MORT
        cause[(cause == 0) & (self.t >= C.DUREE_EPISODE)] = 3                       # temps écoulé
        fini = cause > 0
        self.retour += recompenses
        obs = self.observer()
        infos = {"terminal": terminal, "tronque": fini & ~terminal, "cause": cause,
                 "graines": self.graines_mangees.copy(), "duree": self.t.copy(),
                 "retour": self.retour.copy(), "obs_finale": obs.copy()}
        if fini.any():
            obs = self.reinitialiser(np.flatnonzero(fini))
        return obs, recompenses, fini, infos


def actions_discretes(indices):
    """indices (B,) parmi les 6 actions de config.ACTIONS -> actions continues (B, 2)"""
    return np.asarray(C.ACTIONS, dtype=float)[np.asarray(indices)]

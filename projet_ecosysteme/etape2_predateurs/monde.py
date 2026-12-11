"""
L'écosystème : graines, proies, prédateurs. Simulation continue (pas de générations).

Cycle d'un pas de temps (Ecosysteme.pas) :
    1. perception  : chaque créature lance ses rayons
                     proie      -> [graine, obstacle, prédateur] par rayon + énergie
                     prédateur  -> [proie, obstacle] par rayon + énergie
    2. décision    : MLP -> rotation, vitesse
    3. mouvement   : déplacement, collisions murs / rochers, dépense d'énergie
    4. repas       : proies mangent les graines ; prédateurs mangent les proies
    5. morts       : faim, vieillesse (et prédation à l'étape 4)
    6. naissances  : toute créature assez âgée et assez nourrie fait un enfant (copie mutée)
    7. immigration : si une espèce tombe sous n_min, on ajoute des clones mutés (évite l'extinction)

Les tableaux ont une taille fixe (n_max) ; une case est « libre » quand vivant == False.
"""
import numpy as np

import config as C
from cerveau import genomes_aleatoires, muter, propagation_avant, taille_genome


# ====================================================================== géométrie
def intersection_cercles(origines, directions, centres, rayons):
    """Distance le long de chaque rayon jusqu'au premier cercle touché (inf sinon).
    origines (N,2), directions (N,R,2), centres (K,2), rayons (K,) -> (N,R)
    (même calcul qu'à l'étape 1 : projection t = v·d, distance au rayon h² = |v|² - t²)"""
    if len(centres) == 0 or len(origines) == 0:
        return np.full(directions.shape[:2], np.inf)
    v = centres[None, None, :, :] - origines[:, None, None, :]
    t = np.sum(v * directions[:, :, None, :], axis=-1)
    h2 = np.sum(v * v, axis=-1) - t ** 2
    r2 = np.broadcast_to(rayons, t.shape[-1:])[None, None, :] ** 2
    touche = (t > 0) & (h2 < r2)
    d = np.where(touche, np.maximum(t - np.sqrt(np.clip(r2 - h2, 0, None)), 0), np.inf)
    return d.min(axis=2)


def distance_murs(pos, directions):
    px, py = pos[:, 0:1], pos[:, 1:2]
    dx, dy = directions[..., 0], directions[..., 1]
    with np.errstate(divide='ignore', invalid='ignore'):
        tx = np.where(dx > 0, (C.LARGEUR - px) / dx, np.where(dx < 0, -px / dx, np.inf))
        ty = np.where(dy > 0, (C.HAUTEUR - py) / dy, np.where(dy < 0, -py / dy, np.inf))
    return np.minimum(tx, ty)


# ====================================================================== espèce
class Espece:
    """Une population à taille variable. Paramètres : un dict de config.py (PROIE ou PREDATEUR)."""

    def __init__(self, p, n_canaux, eco, n_depart=None):
        self.p = p
        self.eco = eco
        self.rng = eco.rng
        self.R = p["nb_rayons"]
        self.n_canaux = n_canaux                      # proie : 3, prédateur : 2
        self.n_in = n_canaux * self.R + 1
        self.n_h = p["nb_caches"]
        M = p["n_max"]
        self.genomes = np.zeros((M, taille_genome(self.n_in, self.n_h)))
        self.pos = np.zeros((M, 2))
        self.angle = np.zeros(M)
        self.energie = np.zeros(M)
        self.vivant = np.zeros(M, dtype=bool)
        self.age = np.zeros(M, dtype=int)
        self.age_max = np.zeros(M, dtype=int)
        self.generation = np.zeros(M, dtype=int)       # 0 = fondateur, n = n-ième descendant
        self.lignee = np.zeros(M, dtype=int)           # identifiant du fondateur dont on descend
        self.enfants = np.zeros(M, dtype=int)          # nombre d'enfants faits
        self.repas = np.zeros(M, dtype=int)            # graines (proie) ou proies (prédateur) mangées
        self.digestion = np.zeros(M, dtype=int)        # prédateurs : pas avant de pouvoir remanger
        self.offsets = np.linspace(-p["champ_vision"] / 2, p["champ_vision"] / 2, self.R)
        # pour l'affichage / l'analyse
        self.X = np.zeros((M, self.n_in))
        self.cachee = np.zeros((M, self.n_h))
        self.actions = np.zeros((M, 2))
        self.dist_rayons = np.zeros((M, self.R))
        self.type_rayons = np.zeros((M, self.R), dtype=int)
        # compteurs cumulés
        self.naissances = 0
        self.morts = {"faim": 0, "vieillesse": 0, "prédation": 0}
        self.immigrants = 0
        self.prochaine_lignee = 0

        self.fonder(p["n_initial"] if n_depart is None else n_depart)

    def fonder(self, n):
        """Ajoute n fondateurs (cerveaux aléatoires, chacun ouvre sa propre lignée)."""
        idx = self.cases_libres()[:n]
        self.genomes[idx] = genomes_aleatoires(len(idx), self.rng, self.n_in, self.n_h)
        for i in idx:
            self._naitre(i, generation=0, lignee=None)

    # -------------------------------------------------------------- naissance
    def _naitre(self, i, generation, lignee, pos=None, energie=None):
        p = self.p
        self.pos[i] = self.eco.position_libre(p["rayon"]) if pos is None else pos
        self.angle[i] = self.rng.uniform(0, 2 * np.pi)
        self.energie[i] = p["energie_initiale"] if energie is None else energie
        self.vivant[i] = True
        self.age[i] = 0
        self.age_max[i] = int(p["age_max"] * self.rng.uniform(0.8, 1.2))
        self.generation[i] = generation
        if lignee is None:
            lignee = self.prochaine_lignee
            self.prochaine_lignee += 1
        self.lignee[i] = lignee
        self.enfants[i] = 0
        self.repas[i] = 0
        self.digestion[i] = 0

    def cases_libres(self):
        return np.flatnonzero(~self.vivant)

    @property
    def n(self):
        return int(self.vivant.sum())

    # -------------------------------------------------------------- perception
    def directions(self, idx):
        a = self.angle[idx, None] + self.offsets[None, :]
        return np.stack([np.cos(a), np.sin(a)], axis=-1)

    def percevoir(self, cibles):
        """cibles : liste de (centres, rayons) dans l'ordre des canaux, SAUF le canal obstacle
        qui est inséré automatiquement en 2e position. Les obstacles cachent ce qui est derrière."""
        idx = np.flatnonzero(self.vivant)
        self.X[:] = 0
        if len(idx) == 0:
            return
        D = self.directions(idx)
        portee = self.p["portee"]
        rochers = self.eco.rochers
        d_obst = np.minimum(intersection_cercles(self.pos[idx], D, rochers[:, :2], rochers[:, 2]),
                            distance_murs(self.pos[idx], D))
        canaux = []
        d_min = np.minimum(d_obst, portee)
        type_r = np.where(d_obst <= portee, 2, 0)
        for k, (centres, rayons) in enumerate(cibles):
            d = intersection_cercles(self.pos[idx], D, centres, rayons)
            d = np.where(d < d_obst, d, np.inf)                           # occlusion
            canaux.append(np.clip(1 - d / portee, 0, 1))
            plus_proche = d < d_min
            type_r = np.where(plus_proche, 1 if k == 0 else 3, type_r)    # 1 nourriture, 3 danger
            d_min = np.minimum(d_min, d)
        prox_obst = np.clip(1 - d_obst / portee, 0, 1)
        canaux.insert(1, prox_obst)
        X = np.concatenate(canaux + [(self.energie[idx] / self.p["energie_max"])[:, None]], axis=1)
        self.X[idx] = X
        self.dist_rayons[idx] = d_min
        self.type_rayons[idx] = type_r

    def decider(self):
        idx = np.flatnonzero(self.vivant)
        self.actions[:] = 0
        if len(idx):
            a, h = propagation_avant(self.genomes[idx], self.X[idx], self.n_h)
            self.actions[idx] = a
            self.cachee[idx] = h

    # -------------------------------------------------------------- mouvement
    def bouger(self):
        p = self.p
        v = self.vivant
        rot = self.actions[:, 0] * p["rotation_max"]
        vit = self.actions[:, 1] * p["vitesse_max"]
        self.angle[v] = (self.angle[v] + rot[v]) % (2 * np.pi)
        self.pos[v] += np.stack([np.cos(self.angle[v]), np.sin(self.angle[v])], axis=1) * vit[v, None]
        r = p["rayon"]
        self.pos[:, 0] = np.clip(self.pos[:, 0], r, C.LARGEUR - r)
        self.pos[:, 1] = np.clip(self.pos[:, 1], r, C.HAUTEUR - r)
        for (cx, cy, cr) in self.eco.rochers:
            dv = self.pos - [cx, cy]
            dist = np.hypot(dv[:, 0], dv[:, 1]) + 1e-9
            dedans = v & (dist < cr + r)
            self.pos[dedans] = np.array([cx, cy]) + dv[dedans] / dist[dedans, None] * (cr + r)
        self.energie[v] -= p["cout_base"] + p["cout_mouvement"] * self.actions[v, 1]
        self.age[v] += 1
        self.digestion[v] = np.maximum(self.digestion[v] - 1, 0)

    # -------------------------------------------------------------- morts et naissances
    def mourir(self, masque, cause):
        masque = masque & self.vivant
        self.vivant[masque] = False
        self.morts[cause] += int(masque.sum())

    def mortalite_naturelle(self):
        self.mourir(self.energie <= 0, "faim")
        self.mourir(self.age >= self.age_max, "vieillesse")

    reproduction = True      # False pendant les duels (duels.py)

    def reproduire(self):
        if not self.reproduction:
            return
        p = self.p
        parents = np.flatnonzero(self.vivant & (self.energie >= p["seuil_repro"]) & (self.age >= p["age_maturite"]))
        libres = list(self.cases_libres())
        self.rng.shuffle(parents)
        for i in parents:
            if not libres:
                break
            j = libres.pop(0)
            self.genomes[j] = muter(self.genomes[i], self.rng, C.PROBA_MUTATION, C.FORCE_MUTATION)
            pos = self.pos[i] + self.rng.normal(0, 3 * p["rayon"], 2)
            pos = np.clip(pos, p["rayon"], [C.LARGEUR - p["rayon"], C.HAUTEUR - p["rayon"]])
            self.energie[i] -= p["energie_enfant"]
            self._naitre(j, self.generation[i] + 1, self.lignee[i], pos=pos, energie=p["energie_enfant"])
            self.enfants[i] += 1
            self.naissances += 1

    def immigration(self):
        if not self.actif:
            return
        self._immigration()

    actif = True

    def _immigration(self):
        """Filet de sécurité : si l'espèce est presque éteinte, on ajoute des copies mutées
        des survivants (ou des cerveaux aléatoires s'il n'y a plus personne)."""
        manque = self.p["n_min"] - self.n
        if manque <= 0:
            return
        vivants = np.flatnonzero(self.vivant)
        for j in self.cases_libres()[:manque]:
            if len(vivants):
                i = self.rng.choice(vivants)
                self.genomes[j] = muter(self.genomes[i], self.rng, C.PROBA_MUTATION, C.FORCE_MUTATION)
                self._naitre(j, self.generation[i], self.lignee[i])
            else:
                self.genomes[j] = genomes_aleatoires(1, self.rng, self.n_in, self.n_h)[0]
                self._naitre(j, 0, None)
            self.immigrants += 1


# ====================================================================== écosystème
class Ecosysteme:
    def __init__(self, rng=None):
        self.rng = rng if rng is not None else np.random.default_rng(C.GRAINE_ALEATOIRE)
        self.rochers = np.array(C.ROCHERS, dtype=float).reshape(-1, 3)
        # la prairie : au plus GRAINES_MAX graines ; elle en produit PRODUCTION_GRAINES par pas
        self.graines = np.array([self.position_libre(C.RAYON_GRAINE) for _ in range(C.GRAINES_MAX)])
        self.graine_active = np.zeros(C.GRAINES_MAX, dtype=bool)
        self.graine_active[:C.GRAINES_INITIALES] = True
        self.reserve_pousse = 0.0
        self.proies = Espece(C.PROIE, 3, self)
        # les prédateurs sont introduits plus tard : les proies ont d'abord le temps d'apprendre à manger
        self.preds = Espece(C.PREDATEUR, 2, self, n_depart=0)
        self.preds.actif = False
        self.t = 0

    def position_libre(self, marge):
        while True:
            p = self.rng.uniform([marge + 5, marge + 5], [C.LARGEUR - marge - 5, C.HAUTEUR - marge - 5])
            d = np.hypot(*(self.rochers[:, :2] - p).T)
            if np.all(d > self.rochers[:, 2] + marge + 5):
                return p

    def pousser(self):
        """La prairie produit PRODUCTION_GRAINES graine(s) par pas (fraction cumulée),
        à des positions aléatoires, tant qu'il reste de la place (GRAINES_MAX)."""
        self.reserve_pousse += C.PRODUCTION_GRAINES
        while self.reserve_pousse >= 1:
            self.reserve_pousse -= 1
            libres = np.flatnonzero(~self.graine_active)
            if len(libres) == 0:
                break
            f = libres[0]
            self.graines[f] = self.position_libre(C.RAYON_GRAINE)
            self.graine_active[f] = True

    def pas(self):
        Q, P = self.proies, self.preds
        self.pousser()
        if self.t == C.INTRODUCTION_PREDATEURS:
            P.fonder(P.p["n_initial"])
            P.actif = True
        q_viv, p_viv = np.flatnonzero(Q.vivant), np.flatnonzero(P.vivant)
        # 1. perception
        g = self.graines[self.graine_active]
        Q.percevoir([(g, np.full(len(g), C.RAYON_GRAINE)),
                     (P.pos[p_viv], np.full(len(p_viv), P.p["rayon"]))])
        P.percevoir([(Q.pos[q_viv], np.full(len(q_viv), Q.p["rayon"]))])
        # 2. décision  3. mouvement
        Q.decider(); P.decider()
        Q.bouger(); P.bouger()
        # 4a. les proies mangent les graines
        q_viv = np.flatnonzero(Q.vivant)
        g_act = np.flatnonzero(self.graine_active)
        if len(q_viv) and len(g_act):
            d = np.linalg.norm(Q.pos[q_viv, None, :] - self.graines[None, g_act, :], axis=2)
            for k in np.flatnonzero(d.min(axis=0) < Q.p["rayon"] + C.RAYON_GRAINE):
                i = q_viv[int(np.argmin(d[:, k]))]
                Q.repas[i] += 1
                Q.energie[i] = min(Q.energie[i] + Q.p["gain_repas"], Q.p["energie_max"])
                self.graine_active[g_act[k]] = False          # mangée : elle disparaît
        # 4b. les prédateurs mangent les proies
        p_viv = np.flatnonzero(P.vivant & (P.digestion == 0))
        q_viv = np.flatnonzero(Q.vivant)
        if len(p_viv) and len(q_viv):
            d = np.linalg.norm(P.pos[p_viv, None, :] - Q.pos[None, q_viv, :], axis=2)
            contact = d < P.p["rayon"] + Q.p["rayon"]
            for a in self.rng.permutation(len(p_viv)):
                cand = np.flatnonzero(contact[a] & Q.vivant[q_viv])
                if len(cand) == 0:
                    continue
                b = q_viv[cand[np.argmin(d[a, cand])]]
                i = p_viv[a]
                Q.vivant[b] = False
                Q.morts["prédation"] += 1
                P.repas[i] += 1
                P.energie[i] = min(P.energie[i] + P.p["gain_repas"], P.p["energie_max"])
                P.digestion[i] = P.p["digestion"]
        # 5. morts  6. naissances  7. immigration
        for E in (Q, P):
            E.mortalite_naturelle()
            E.reproduire()
            E.immigration()
        self.t += 1

    # ------------------------------------------------------------ sauvegarde / reprise
    CHAMPS = ["genomes", "pos", "angle", "energie", "vivant", "age", "age_max",
              "generation", "lignee", "enfants", "repas", "digestion"]

    def sauver(self, chemin):
        d = {"t": self.t, "graines": self.graines, "graine_active": self.graine_active}
        for nom, E in (("proies", self.proies), ("preds", self.preds)):
            for c in self.CHAMPS:
                d[f"{nom}_{c}"] = getattr(E, c)
        np.savez_compressed(chemin, **d)

    @classmethod
    def charger(cls, chemin, rng=None):
        eco = cls(rng)
        d = np.load(chemin)
        eco.t = int(d["t"])
        eco.graines = d["graines"].copy()
        eco.graine_active = d["graine_active"].copy()
        for nom, E in (("proies", eco.proies), ("preds", eco.preds)):
            for c in cls.CHAMPS:
                setattr(E, c, d[f"{nom}_{c}"].copy())
            E.prochaine_lignee = int(E.lignee.max()) + 1
        eco.preds.actif = eco.t >= C.INTRODUCTION_PREDATEURS
        return eco

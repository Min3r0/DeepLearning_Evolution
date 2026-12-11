"""
Le monde 2D : une arène carrée, des rochers, des graines, et la population de créatures.

Toute la physique est vectorisée NumPy : une créature = une ligne dans les tableaux
`pos`, `angle`, `energie`, ... On met à jour toute la population d'un coup.

Cycle d'un pas de temps :
    1. percevoir()  -> chaque créature lance NB_RAYONS rayons et mesure
                       la proximité de la nourriture et des obstacles
    2. le cerveau transforme ces perceptions en actions (voir cerveau.py)
    3. agir(actions) -> rotation, déplacement, collisions, dépense d'énergie,
                       consommation des graines, morts
"""
import numpy as np

import config as C


class Monde:
    def __init__(self, n_creatures, rng):
        self.rng = rng
        self.n = n_creatures
        self.rochers = np.array(C.ROCHERS, dtype=float).reshape(-1, 3)
        self.nourriture = np.array([self._position_libre(C.RAYON_NOURRITURE)
                                    for _ in range(C.NB_NOURRITURE)])
        self.pos = np.array([self._position_libre(C.RAYON_CREATURE) for _ in range(n_creatures)])
        self.angle = rng.uniform(0, 2 * np.pi, n_creatures)
        self.energie = np.full(n_creatures, C.ENERGIE_INITIALE)
        self.vivant = np.ones(n_creatures, dtype=bool)
        self.graines = np.zeros(n_creatures, dtype=int)   # nombre de graines mangées
        self.age = np.zeros(n_creatures, dtype=int)        # nombre de pas survécus
        self.distance = np.zeros(n_creatures)              # distance totale parcourue
        self.t = 0
        # décalage angulaire de chaque rayon par rapport au regard de la créature
        self.offsets = np.linspace(-C.CHAMP_VISION / 2, C.CHAMP_VISION / 2, C.NB_RAYONS)
        self.derniere_perception = np.zeros((n_creatures, C.NB_ENTREES))
        self.dist_rayons = np.full((n_creatures, C.NB_RAYONS), C.PORTEE_VISION)  # pour l'affichage
        self.type_rayons = np.zeros((n_creatures, C.NB_RAYONS), dtype=int)       # 0 rien, 1 graine, 2 obstacle

    # ------------------------------------------------------------ utilitaires
    def _position_libre(self, marge):
        """Tire une position aléatoire qui n'est ni dans un rocher ni collée à un mur."""
        while True:
            p = self.rng.uniform([marge + 5, marge + 5], [C.LARGEUR - marge - 5, C.HAUTEUR - marge - 5])
            if len(self.rochers) == 0:
                return p
            d = np.hypot(*(self.rochers[:, :2] - p).T)
            if np.all(d > self.rochers[:, 2] + marge + 5):
                return p

    @staticmethod
    def _intersection_cercles(origines, directions, centres, rayons):
        """Distance le long de chaque rayon jusqu'au premier cercle touché (inf sinon).

        origines   (N, 2)      position des créatures
        directions (N, R, 2)   vecteurs unitaires des rayons
        centres    (K, 2), rayons (K,)  les cercles (graines ou rochers)
        -> (N, R)

        Géométrie : v = centre - origine ; t = v·d est la projection du centre sur le
        rayon ; h² = |v|² - t² est la distance² du centre au rayon. Le rayon touche
        le cercle si t > 0 et h² < r² ; le point d'entrée est à t - sqrt(r² - h²).
        """
        if len(centres) == 0:
            return np.full(directions.shape[:2], np.inf)
        v = centres[None, None, :, :] - origines[:, None, None, :]          # (N,1,K,2)
        t = np.sum(v * directions[:, :, None, :], axis=-1)                  # (N,R,K)
        h2 = np.sum(v * v, axis=-1) - t ** 2                                # (N,R,K)
        r2 = rayons[None, None, :] ** 2
        touche = (t > 0) & (h2 < r2)
        d = t - np.sqrt(np.clip(r2 - h2, 0, None))
        d = np.where(touche, np.maximum(d, 0), np.inf)
        return d.min(axis=2)

    def _distance_murs(self, directions):
        """Distance le long de chaque rayon jusqu'au bord de l'arène. -> (N, R)"""
        px = self.pos[:, 0:1]
        py = self.pos[:, 1:2]
        dx = directions[..., 0]
        dy = directions[..., 1]
        with np.errstate(divide='ignore', invalid='ignore'):
            tx = np.where(dx > 0, (C.LARGEUR - px) / dx, np.where(dx < 0, -px / dx, np.inf))
            ty = np.where(dy > 0, (C.HAUTEUR - py) / dy, np.where(dy < 0, -py / dy, np.inf))
        return np.minimum(tx, ty)

    # ------------------------------------------------------------ perception
    def percevoir(self):
        """Construit le vecteur d'entrée du cerveau pour chaque créature. -> (N, NB_ENTREES)

        Pour chaque rayon : proximité = 1 - distance / portée (1 = collé, 0 = rien en vue).
        Entrées = [proximité graine × R, proximité obstacle × R, énergie / ENERGIE_MAX]
        Une graine cachée derrière un obstacle n'est pas vue (occlusion).
        """
        a = self.angle[:, None] + self.offsets[None, :]                    # (N,R)
        directions = np.stack([np.cos(a), np.sin(a)], axis=-1)             # (N,R,2)

        d_graine = self._intersection_cercles(self.pos, directions, self.nourriture,
                                              np.full(len(self.nourriture), C.RAYON_NOURRITURE))
        d_rocher = self._intersection_cercles(self.pos, directions, self.rochers[:, :2], self.rochers[:, 2])
        d_obstacle = np.minimum(d_rocher, self._distance_murs(directions))
        d_graine = np.where(d_graine < d_obstacle, d_graine, np.inf)       # occlusion

        prox_graine = np.clip(1 - d_graine / C.PORTEE_VISION, 0, 1)
        prox_obst = np.clip(1 - d_obstacle / C.PORTEE_VISION, 0, 1)
        energie = (self.energie / C.ENERGIE_MAX)[:, None]
        X = np.concatenate([prox_graine, prox_obst, energie], axis=1)
        X[~self.vivant] = 0

        # infos gardées pour le dessin des rayons
        d_aff = np.minimum(np.minimum(d_graine, d_obstacle), C.PORTEE_VISION)
        self.dist_rayons = d_aff
        self.type_rayons = np.where(d_graine <= C.PORTEE_VISION, 1,
                                    np.where(d_obstacle <= C.PORTEE_VISION, 2, 0))
        self.derniere_perception = X
        return X

    # ------------------------------------------------------------ action
    def agir(self, actions):
        """Applique les actions [rotation, vitesse] et fait avancer le monde d'un pas."""
        v = self.vivant
        rot = actions[:, 0] * C.ROTATION_MAX
        vit = actions[:, 1] * C.VITESSE_MAX
        rot[~v] = 0
        vit[~v] = 0

        self.angle = (self.angle + rot) % (2 * np.pi)
        depl = np.stack([np.cos(self.angle), np.sin(self.angle)], axis=1) * vit[:, None]
        self.pos += depl
        self.distance += vit

        # collisions avec les murs : on reste dans l'arène
        r = C.RAYON_CREATURE
        self.pos[:, 0] = np.clip(self.pos[:, 0], r, C.LARGEUR - r)
        self.pos[:, 1] = np.clip(self.pos[:, 1], r, C.HAUTEUR - r)
        # collisions avec les rochers : on repousse la créature à la surface
        for (cx, cy, cr) in self.rochers:
            dvec = self.pos - [cx, cy]
            dist = np.hypot(dvec[:, 0], dvec[:, 1]) + 1e-9
            dedans = dist < cr + r
            self.pos[dedans] = np.array([cx, cy]) + dvec[dedans] / dist[dedans, None] * (cr + r)

        # métabolisme : vivre coûte de l'énergie, bouger encore plus
        self.energie[v] -= C.COUT_BASE + C.COUT_MOUVEMENT * actions[v, 1]

        # manger : une graine touchée est mangée par la créature la plus proche
        dg = np.linalg.norm(self.pos[:, None, :] - self.nourriture[None, :, :], axis=2)  # (N,F)
        dg[~v] = np.inf
        mangeable = dg.min(axis=0) < (C.RAYON_CREATURE + C.RAYON_NOURRITURE)
        for f in np.flatnonzero(mangeable):
            i = int(np.argmin(dg[:, f]))
            self.graines[i] += 1
            self.energie[i] = min(self.energie[i] + C.ENERGIE_PAR_GRAINE, C.ENERGIE_MAX)
            self.nourriture[f] = self._position_libre(C.RAYON_NOURRITURE)  # repousse ailleurs

        # mort par épuisement
        morts = v & (self.energie <= 0)
        self.vivant[morts] = False
        self.energie[morts] = 0
        self.age[self.vivant] += 1
        self.t += 1

    def fitness(self):
        """Score évolutif : graines mangées + petit bonus de survie (départage les ex-aequo)."""
        return self.graines + 0.5 * self.age / C.DUREE_GENERATION

    def termine(self):
        return self.t >= C.DUREE_GENERATION or not self.vivant.any()

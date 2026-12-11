"""
Les nouveaux « yeux » de la proie : une image de 3 x 32 x 32 pixels au lieu de 9 rayons.

    env = MondesVision(16)
    obs = env.reinitialiser()      # (16, 3 073) = image aplatie (3 x 32 x 32) + énergie
    obs, r, fini, infos = env.pas(actions)

MondesVision HÉRITE des mondes de l'étape 3 : physique, prédateurs, graines, récompenses et fins d'épisode
sont exactement les mêmes. Seule la méthode observer() change.

Comment on dessine l'image (vectorisé sur les B mondes, sans moteur graphique) :
  1. on place une grille de 32 x 32 points autour de la proie, tournée avec elle (le haut = devant) ;
  2. pour chaque point, on calcule la distance au bord de l'objet le plus proche de chaque type ;
  3. on la transforme en intensité ∈ [0, 1] : 1 dans l'objet, 0 au-delà d'un pixel, dégradé entre les deux
     (« anticrénelage » : une graine plus petite qu'un pixel reste visible, en gris).
Différence avec les rayons : c'est une vue DE DESSUS, sur 360°, et les rochers ne cachent rien.
"""
import numpy as np

import config_vision as V
from environnement import Mondes

C = V.C


def grille_egocentrique(n=V.TAILLE_IMAGE, taille_pixel=V.TAILLE_PIXEL):
    """Coordonnées (devant, droite) du centre de chaque pixel, dans le repère de la proie -> (n, n, 2).
    Ligne 0 = le plus loin DEVANT la proie ; colonne 0 = le plus à GAUCHE."""
    k = np.arange(n) + 0.5 - n / 2                          # -15,5 … +15,5
    devant = -k[:, None] * taille_pixel                      # ligne i : de +155 (haut) à -155 (bas)
    droite = k[None, :] * taille_pixel                       # colonne j : de -155 (gauche) à +155 (droite)
    return np.stack(np.broadcast_arrays(devant, droite), axis=-1)


GRILLE = grille_egocentrique()


def points_monde(pos, angle, grille=GRILLE):
    """Position dans le monde de chaque pixel. pos (B,2), angle (B,) -> (B, n, n, 2)
    Le monde est vu comme un écran (y vers le bas) : « à droite » de la direction (cos a, sin a)
    est donc (-sin a, cos a)."""
    u = np.stack([np.cos(angle), np.sin(angle)], axis=-1)[:, None, None, :]      # devant
    v = np.stack([-np.sin(angle), np.cos(angle)], axis=-1)[:, None, None, :]     # droite
    return pos[:, None, None, :] + grille[..., 0:1] * u + grille[..., 1:2] * v


def intensite(distance_au_bord, taille_pixel=V.TAILLE_PIXEL):
    """Distance au bord d'un objet (négative à l'intérieur) -> intensité du pixel ∈ [0, 1]."""
    return np.clip(1 - distance_au_bord / taille_pixel, 0, 1)


def bord_disques(points, centres, rayons):
    """Distance de chaque point au bord du disque le plus proche.
    points (B,n,n,2), centres (B,K,2), rayons (K,) -> (B,n,n) ; +inf s'il n'y a aucun disque.
    Astuce de calcul : |p - c|² = |p|² + |c|² - 2 p·c, le produit p·c étant un produit matriciel (rapide)."""
    B, n = points.shape[0], points.shape[1]
    if centres.shape[1] == 0:
        return np.full((B, n, n), np.inf, dtype=np.float32)
    p = points.reshape(B, n * n, 2).astype(np.float32)
    c = np.asarray(centres, dtype=np.float32)
    d2 = (p ** 2).sum(-1)[:, :, None] + (c ** 2).sum(-1)[:, None, :] - 2 * p @ c.transpose(0, 2, 1)   # (B, n*n, K)
    d = np.sqrt(np.maximum(d2, 0)) - np.asarray(rayons, dtype=np.float32)
    return d.min(axis=2).reshape(B, n, n)


def bord_arene(points):
    """Distance au mur le plus proche, positive HORS de l'arène (négative dedans) -> (B,n,n)."""
    x, y = points[..., 0], points[..., 1]
    return np.maximum.reduce([-x, x - C.LARGEUR, -y, y - C.HAUTEUR])


def rendre_images(pos, angle, graines, pos_pred, rochers):
    """Image égocentrique de chaque monde -> (B, 3, n, n) float32, canaux [graines, obstacles, prédateurs]."""
    pts = points_monde(pos, angle)
    B = len(pos)
    i_graines = intensite(bord_disques(pts, graines, np.full(graines.shape[1], C.RAYON_GRAINE)))
    d_rochers = bord_disques(pts, np.broadcast_to(rochers[None, :, :2], (B, len(rochers), 2)), rochers[:, 2])
    # hors de l'arène, tout est « obstacle » : le mur est un objet dont la distance au bord est -bord_arene
    i_obstacles = np.maximum(intensite(d_rochers), intensite(-bord_arene(pts)))
    i_predateurs = intensite(bord_disques(pts, pos_pred, np.full(pos_pred.shape[1], C.PREDATEUR["rayon"])))
    return np.stack([i_graines, i_obstacles, i_predateurs], axis=1).astype(np.float32)


class MondesVision(Mondes):
    """Les mondes de l'étape 3, mais la proie reçoit une image au lieu de ses 28 capteurs."""

    def observer(self):
        """-> (B, 3 073) : image 3 x 32 x 32 aplatie, puis énergie / énergie max.
        On garde un vecteur plat pour réutiliser tel quel le PPO de l'étape 3 ;
        le réseau convolutif le remet en forme d'image (reseaux_vision.py)."""
        super().observer()                       # met à jour les rayons, pour l'affichage seulement
        self.image = rendre_images(self.pos, self.angle, self.graines, self.pos_pred, self.rochers)
        energie = (self.energie / C.PROIE["energie_max"]).astype(np.float32)[:, None]
        return np.concatenate([self.image.reshape(self.B, -1), energie], axis=1)

"""
Mesures du COMPORTEMENT appris, calculées directement sur les cerveaux (sans simulation).

Principe (même idée que eco1_reflexes à l'étape 1) : on présente au cerveau une situation
artificielle — un seul objet vu sur un seul rayon — et on lit sa réponse. En balayant tous
les rayons de gauche à droite, on obtient la corrélation entre l'angle de l'objet et la rotation :
    +1  = se tourne vers l'objet (attirance)       -1 = se détourne de l'objet (fuite)
     0  = l'objet ne change rien à la direction
"""
import numpy as np

from cerveau import propagation_avant


def _reponses(espece, idx, canal, proximite=0.6):
    """Réponse de chaque individu idx quand un objet du canal donné est vu sur chaque rayon.
    -> rotations (n, R), vitesses (n, R), vitesse_sans_rien (n,)"""
    R, n_in = espece.R, espece.n_in
    n = len(idx)
    X = np.zeros((n, R + 1, n_in))
    X[:, :, -1] = 0.5                                   # énergie moyenne
    for k in range(R):
        X[:, k, canal * R + k] = proximite              # objet vu uniquement sur le rayon k
    # dernière situation (indice R) : rien en vue
    G = np.repeat(espece.genomes[idx], R + 1, axis=0)
    a, _ = propagation_avant(G, X.reshape(n * (R + 1), n_in), espece.n_h)
    a = a.reshape(n, R + 1, 2)
    return a[:, :R, 0], a[:, :R, 1], a[:, R, 1]


def correlation_angle(rotations, R):
    angles = np.linspace(-1, 1, R)
    r = rotations - rotations.mean(axis=1, keepdims=True)
    a = angles - angles.mean()
    den = np.sqrt((r ** 2).sum(axis=1) * (a ** 2).sum()) + 1e-12
    return (r * a).sum(axis=1) / den                    # une corrélation par individu


def mesurer(eco):
    """Dictionnaire des réflexes moyens des proies et des prédateurs vivants."""
    out = {}
    Q, P = eco.proies, eco.preds
    q = np.flatnonzero(Q.vivant)
    if len(q):
        rot, vit, vit0 = _reponses(Q, q, canal=0)
        out["proie_attirance_graine"] = float(correlation_angle(rot, Q.R).mean())
        rot, vit, vit0 = _reponses(Q, q, canal=2)
        out["proie_fuite"] = float(correlation_angle(rot, Q.R).mean())          # négatif attendu
        out["proie_acceleration_danger"] = float((vit.mean(axis=1) - vit0).mean())
        out["proie_vitesse"] = float(vit0.mean())
    p = np.flatnonzero(P.vivant)
    if len(p):
        rot, vit, vit0 = _reponses(P, p, canal=0)
        out["pred_poursuite"] = float(correlation_angle(rot, P.R).mean())
        out["pred_acceleration_proie"] = float((vit.mean(axis=1) - vit0).mean())
        out["pred_vitesse"] = float(vit0.mean())
    return out

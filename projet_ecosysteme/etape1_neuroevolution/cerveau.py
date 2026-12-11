"""
Cerveau des créatures : un perceptron multicouche (MLP) écrit en NumPy.

    entrées (15) --W1,b1--> couche cachée (12, tanh) --W2,b2--> sorties (2)

Particularité : on calcule le cerveau de TOUTE la population en une seule fois.
Les poids de la créature i sont W1[i], b1[i], W2[i], b2[i] — on empile donc
les matrices sur un premier axe « population » (comme un batch de réseaux).

Le génome d'une créature = tous ses poids mis à plat dans un seul vecteur.
C'est ce vecteur que l'évolution va muter et croiser (aucun gradient ici).
"""
import numpy as np

import config as C


def taille_genome(n_in=C.NB_ENTREES, n_h=C.NB_CACHES, n_out=C.NB_SORTIES):
    """Nombre de paramètres d'un cerveau = longueur du génome."""
    return n_in * n_h + n_h + n_h * n_out + n_out


def genomes_aleatoires(n, rng, n_in=C.NB_ENTREES, n_h=C.NB_CACHES, n_out=C.NB_SORTIES):
    """Population initiale : poids tirés selon une loi normale (init. type Xavier)."""
    g = np.empty((n, taille_genome(n_in, n_h, n_out)))
    W1, b1, W2, b2 = decouper(g, n_in, n_h, n_out)
    W1[:] = rng.normal(0, 1 / np.sqrt(n_in), W1.shape)
    b1[:] = 0
    W2[:] = rng.normal(0, 1 / np.sqrt(n_h), W2.shape)
    b2[:] = 0
    return g


def decouper(genomes, n_in=C.NB_ENTREES, n_h=C.NB_CACHES, n_out=C.NB_SORTIES):
    """Vue (sans copie) du génome sous forme de matrices de poids.

    genomes : (N, G)  ->  W1 (N, n_in, n_h), b1 (N, n_h), W2 (N, n_h, n_out), b2 (N, n_out)
    """
    N = genomes.shape[0]
    i = 0
    W1 = genomes[:, i:i + n_in * n_h].reshape(N, n_in, n_h); i += n_in * n_h
    b1 = genomes[:, i:i + n_h];                              i += n_h
    W2 = genomes[:, i:i + n_h * n_out].reshape(N, n_h, n_out); i += n_h * n_out
    b2 = genomes[:, i:i + n_out]
    return W1, b1, W2, b2


def propagation_avant(genomes, X):
    """Propagation avant pour toute la population.

    X : (N, n_in) — les perceptions de chaque créature
    Retourne :
        actions (N, 2) : [rotation dans [-1, 1], vitesse dans [0, 1]]
        cachee  (N, n_h) : activations de la couche cachée (pour la visualisation)
    """
    W1, b1, W2, b2 = decouper(genomes)
    # einsum 'ni,nih->nh' : pour chaque créature n, X[n] @ W1[n]
    z1 = np.einsum('ni,nih->nh', X, W1) + b1
    cachee = np.tanh(z1)
    z2 = np.einsum('nh,nho->no', cachee, W2) + b2
    rotation = np.tanh(z2[:, 0])                  # tourner à gauche (-1) ... droite (+1)
    vitesse = 1 / (1 + np.exp(-z2[:, 1]))         # sigmoïde : 0 = arrêt, 1 = pleine vitesse
    return np.stack([rotation, vitesse], axis=1), cachee

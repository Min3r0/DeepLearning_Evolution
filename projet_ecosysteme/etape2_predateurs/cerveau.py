"""
Cerveau MLP (identique à l'étape 1, mais les dimensions sont maintenant des paramètres,
car proies et prédateurs n'ont pas le même nombre d'entrées).

    entrées --W1,b1--> couche cachée (tanh) --W2,b2--> [rotation (tanh), vitesse (sigmoïde)]

Le génome = tous les poids mis à plat. Toute une population est calculée d'un coup (einsum).
"""
import numpy as np

N_SORTIES = 2


def taille_genome(n_in, n_h, n_out=N_SORTIES):
    return n_in * n_h + n_h + n_h * n_out + n_out


def decouper(genomes, n_in, n_h, n_out=N_SORTIES):
    """genomes (N, G) -> vues W1 (N,n_in,n_h), b1 (N,n_h), W2 (N,n_h,n_out), b2 (N,n_out)"""
    N = genomes.shape[0]
    i = 0
    W1 = genomes[:, i:i + n_in * n_h].reshape(N, n_in, n_h); i += n_in * n_h
    b1 = genomes[:, i:i + n_h];                              i += n_h
    W2 = genomes[:, i:i + n_h * n_out].reshape(N, n_h, n_out); i += n_h * n_out
    b2 = genomes[:, i:i + n_out]
    return W1, b1, W2, b2


def genomes_aleatoires(n, rng, n_in, n_h, n_out=N_SORTIES):
    """Initialisation type Xavier : W ~ N(0, 1/n_entrées), biais nuls."""
    g = np.zeros((n, taille_genome(n_in, n_h, n_out)))
    W1, _, W2, _ = decouper(g, n_in, n_h, n_out)
    W1[:] = rng.normal(0, 1 / np.sqrt(n_in), W1.shape)
    W2[:] = rng.normal(0, 1 / np.sqrt(n_h), W2.shape)
    return g


def propagation_avant(genomes, X, n_h):
    """X (N, n_in) -> actions (N, 2) = [rotation ∈ [-1,1], vitesse ∈ [0,1]], cachee (N, n_h)"""
    n_in = X.shape[1]
    W1, b1, W2, b2 = decouper(genomes, n_in, n_h)
    cachee = np.tanh(np.einsum('ni,nih->nh', X, W1) + b1)
    z2 = np.einsum('nh,nho->no', cachee, W2) + b2
    rotation = np.tanh(z2[:, 0])
    vitesse = 1 / (1 + np.exp(-z2[:, 1]))
    return np.stack([rotation, vitesse], axis=1), cachee


def muter(genome, rng, proba, force):
    """Reproduction asexuée : l'enfant est une copie du parent avec un bruit gaussien sur quelques poids."""
    masque = rng.random(genome.shape) < proba
    return genome + masque * rng.normal(0, force, genome.shape)

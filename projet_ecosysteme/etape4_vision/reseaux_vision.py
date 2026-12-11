"""
Le cerveau de l'étape 4 : un acteur-critique dont l'entrée passe d'abord par un RÉSEAU CONVOLUTIF.

Pourquoi des convolutions plutôt qu'un perceptron multicouche (MLP) sur les 3 072 pixels ?
  - PARTAGE DES POIDS : un filtre 4 x 4 (48 poids pour 3 canaux) glisse sur toute l'image.
    Une graine est reconnue avec les MÊMES poids qu'elle soit à gauche ou à droite :
    le réseau n'a pas à réapprendre « graine » pour chacune des 1 024 positions.
  - LOCALITÉ : chaque neurone ne regarde qu'un petit voisinage ; les couches suivantes
    combinent ces voisinages en motifs plus grands (hiérarchie de caractéristiques).
  - On garde quand même la POSITION : les cartes de sortie restent des images (5 x 5),
    et la couche dense finale sait donc OÙ est la graine (devant, à gauche…).

    ActeurCritiqueCNN
        image 3x32x32 -> [conv 16 -> conv 32 -> conv 32] -> 800 ┐
        énergie (1) ─────────────────────────────────────────── ┴-> dense 128 -> acteur  : 6 logits  -> π(a | s)
                                                                             └-> critique : 1 valeur -> V(s)
    L'encodeur est PARTAGÉ par l'acteur et le critique (habituel avec des images : moins de calcul,
    et les deux profitent des mêmes détecteurs).

Même interface que reseaux.ActeurCritique de l'étape 3 (distribution(obs), valeur(obs)) :
la fonction de perte et la boucle d'entraînement de PPO s'utilisent donc sans changement.
"""
import torch
from torch import nn

import config_vision as V

C = V.C


def sortie_conv(n, noyau, pas):
    """Taille de sortie d'une convolution sans remplissage (padding = 0)."""
    return (n - noyau) // pas + 1


class EncodeurCNN(nn.Module):
    """Observation plate (lot, 3 073) -> caractéristiques (lot, 128)."""

    def __init__(self, h=V.CNN):
        super().__init__()
        couches, n_in, n = [], V.N_CANAUX, V.TAILLE_IMAGE
        for f, k, s in zip(h["filtres"], h["noyaux"], h["pas"]):
            couches += [nn.Conv2d(n_in, f, kernel_size=k, stride=s), nn.ReLU()]
            n_in, n = f, sortie_conv(n, k, s)
        self.convolutions = nn.Sequential(*couches)
        self.n_conv = n_in * n * n                                   # 32 x 5 x 5 = 800
        self.dense = nn.Sequential(nn.Linear(self.n_conv + 1, h["n_dense"]), nn.ReLU())
        self.n_sortie = h["n_dense"]

    def images(self, obs):
        """(lot, 3 073) -> image (lot, 3, 32, 32) et énergie (lot, 1)"""
        return obs[:, :V.N_PIXELS].reshape(-1, V.N_CANAUX, V.TAILLE_IMAGE, V.TAILLE_IMAGE), obs[:, V.N_PIXELS:]

    def forward(self, obs):
        image, energie = self.images(obs)
        z = self.convolutions(image).flatten(1)                      # (lot, 800)
        return self.dense(torch.cat([z, energie], dim=1))           # (lot, 128)


class ActeurCritiqueCNN(nn.Module):
    """Acteur-critique de PPO avec un encodeur convolutif partagé."""

    def __init__(self, n_actions=C.N_ACTIONS):
        super().__init__()
        self.encodeur = EncodeurCNN()
        self.acteur = nn.Linear(self.encodeur.n_sortie, n_actions)
        self.critique = nn.Linear(self.encodeur.n_sortie, 1)
        # comme à l'étape 3 : au départ, toutes les actions sont presque équiprobables
        nn.init.orthogonal_(self.acteur.weight, gain=0.01)
        nn.init.zeros_(self.acteur.bias)

    def distribution(self, obs):
        return torch.distributions.Categorical(logits=self.acteur(self.encodeur(obs)))

    def valeur(self, obs):
        return self.critique(self.encodeur(obs)).squeeze(-1)


def nombre_de_poids(reseau):
    return sum(p.numel() for p in reseau.parameters())

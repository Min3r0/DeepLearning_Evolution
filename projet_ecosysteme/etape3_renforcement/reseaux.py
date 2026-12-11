"""
Les cerveaux de l'étape 3, écrits avec PyTorch (nn.Module).

Même rôle que le MLP NumPy des étapes 1 et 2 (observation -> décision), mais :
  - les poids sont des tenseurs avec requires_grad=True : PyTorch calcule leurs gradients
    par RÉTROPROPAGATION (autograd) à partir d'une FONCTION DE PERTE ;
  - un OPTIMISEUR (Adam) applique la DESCENTE DE GRADIENT.

    ReseauQ          28 -> 64 -> 64 -> 6   une valeur Q(s, a) par action          (DQN)
    ActeurCritique   28 -> 64 -> 64 -> 6   logits de la politique π(a | s)        (PPO, l'acteur)
                     28 -> 64 -> 64 -> 1   valeur V(s) de l'état                   (PPO, le critique)
"""
import torch
from torch import nn

import config as C


def mlp(n_entree, n_sortie, n_caches=C.N_CACHES, activation=nn.ReLU):
    """Perceptron multicouche à deux couches cachées."""
    return nn.Sequential(
        nn.Linear(n_entree, n_caches), activation(),
        nn.Linear(n_caches, n_caches), activation(),
        nn.Linear(n_caches, n_sortie),
    )


class ReseauQ(nn.Module):
    """Q(s, ·) : pour un état s, estime le RETOUR attendu (somme des récompenses futures actualisées)
    si l'on choisit chacune des 6 actions puis que l'on joue au mieux ensuite."""

    def __init__(self, n_entree=C.N_ENTREES, n_actions=C.N_ACTIONS):
        super().__init__()
        self.reseau = mlp(n_entree, n_actions)

    def forward(self, obs):
        return self.reseau(obs)                      # (lot, 6)


class ActeurCritique(nn.Module):
    """L'acteur donne une PROBABILITÉ pour chaque action (politique stochastique) ;
    le critique estime la valeur V(s) de l'état, qui sert de référence pour juger les actions."""

    def __init__(self, n_entree=C.N_ENTREES, n_actions=C.N_ACTIONS):
        super().__init__()
        self.acteur = mlp(n_entree, n_actions, activation=nn.Tanh)
        self.critique = mlp(n_entree, 1, activation=nn.Tanh)
        # initialisation habituelle de PPO : dernière couche de l'acteur très petite
        # -> au départ toutes les actions sont presque équiprobables (exploration maximale)
        nn.init.orthogonal_(self.acteur[-1].weight, gain=0.01)
        nn.init.zeros_(self.acteur[-1].bias)

    def distribution(self, obs):
        return torch.distributions.Categorical(logits=self.acteur(obs))

    def valeur(self, obs):
        return self.critique(obs).squeeze(-1)

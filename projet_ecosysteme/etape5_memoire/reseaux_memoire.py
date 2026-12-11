"""
Le cerveau de l'étape 5 : un acteur-critique RÉCURRENT (GRU ou LSTM).

Un réseau sans mémoire (MLP, CNN) calcule sa sortie à partir de l'observation du moment : a_t = f(o_t).
Un réseau récurrent garde un ÉTAT CACHÉ h qu'il met à jour à chaque pas et qu'il se transmet à lui-même :

    h_t = cellule(o_t, h_{t-1})          a_t = acteur(o_t, h_t)          V_t = critique(o_t, h_t)

h_t résume TOUT le passé de l'épisode : c'est sa mémoire. Les poids de la cellule sont les mêmes à chaque pas
(partage des poids dans le TEMPS, comme le CNN partage ses poids dans l'ESPACE).

    ActeurCritiqueRecurrent
        obs (29) -> dense 64 (tanh) = x_t ──────────────────────────┐
                        └-> cellule GRU ou LSTM (64) -> h_t ──────── ┴-> [x_t, h_t] (128) -> acteur   : 6 logits -> π(a | passé)
                                     ↑ h_{t-1}                                              └> critique : 1 valeur -> V(passé)
    Les têtes reçoivent à la fois l'observation encodée x_t (le PRÉSENT, comme un MLP) et la mémoire h_t (le PASSÉ).
    Sans ce raccourci, tout doit passer par la cellule récurrente, et l'agent apprend nettement plus lentement
    que le MLP même le jour, quand il n'a besoin d'aucune mémoire.

GRU (Cho et al., 2014) : deux portes, z = porte de mise à jour (garder ou remplacer),
r = porte de réinitialisation (quelle part du passé utiliser pour proposer du neuf). Convention de PyTorch :
    ñ_t = tanh(W_n o_t + r ⊙ (U_n h_{t-1}))          proposition
    h_t = z ⊙ h_{t-1} + (1 - z) ⊙ ñ_t                 z ≈ 1 : on garde le souvenir ; z ≈ 0 : on le remplace
LSTM (Hochreiter et Schmidhuber, 1997) : trois portes (oubli, entrée, sortie) et une « cellule mémoire » c
à côté de h. Plus de poids, souvent un peu plus stable sur de très longues durées.

Pour le LSTM, l'état est le couple (h, c) ; on le range dans un seul tenseur [h, c] de taille 128
pour que la boucle d'entraînement traite les deux cellules de la même façon.

Remise à zéro : au premier pas d'un épisode, l'état caché est remis à zéro (debut = 1) :
la proie n'a aucun souvenir du monde précédent, ses oasis étaient ailleurs.
"""
import torch
from torch import nn

import config_memoire as M

C = M.C


class ActeurCritiqueRecurrent(nn.Module):
    def __init__(self, n_entree=M.N_ENTREES, n_actions=C.N_ACTIONS, cellule="gru", n_caches=M.N_CACHES):
        super().__init__()
        self.type_cellule, self.n_caches = cellule, n_caches
        self.encodeur = nn.Sequential(nn.Linear(n_entree, n_caches), nn.Tanh())
        self.cellule = {"gru": nn.GRUCell, "lstm": nn.LSTMCell}[cellule](n_caches, n_caches)
        self.acteur = nn.Linear(2 * n_caches, n_actions)
        self.critique = nn.Linear(2 * n_caches, 1)
        # comme aux étapes 3 et 4 : au départ, toutes les actions sont presque équiprobables
        nn.init.orthogonal_(self.acteur.weight, gain=0.01)
        nn.init.zeros_(self.acteur.bias)

    @property
    def taille_etat(self):
        return 2 * self.n_caches if self.type_cellule == "lstm" else self.n_caches

    def etat_initial(self, n):
        """Mémoire vide pour n mondes -> (n, taille_etat)"""
        return torch.zeros(n, self.taille_etat)

    def pas(self, obs, etat, debut):
        """Un pas de temps. obs (n, 32), etat (n, taille_etat), debut (n,) = 1 au premier pas d'un épisode.
        -> logits (n, 6), valeur (n,), nouvel état (n, taille_etat)"""
        etat = etat * (1.0 - debut)[:, None]                 # nouvel épisode : on oublie tout
        x = self.encodeur(obs)
        if self.type_cellule == "lstm":
            h, c = self.cellule(x, (etat[:, :self.n_caches], etat[:, self.n_caches:]))
            etat = torch.cat([h, c], dim=1)
        else:
            h = etat = self.cellule(x, etat)
        z = torch.cat([x, h], dim=1)                          # présent + passé
        return self.acteur(z), self.critique(z).squeeze(-1), etat

    def derouler(self, obs, etat, debuts):
        """Une séquence. obs (L, n, 32), etat initial (n, taille_etat), debuts (L, n)
        -> logits (L, n, 6), valeurs (L, n), état final.
        C'est ce « déroulement » dans le temps que traverse la rétropropagation (BPTT)."""
        logits, valeurs = [], []
        for t in range(len(obs)):
            lg, v, etat = self.pas(obs[t], etat, debuts[t])
            logits.append(lg); valeurs.append(v)
        return torch.stack(logits), torch.stack(valeurs), etat

    @staticmethod
    def memoire(etat, n_caches=M.N_CACHES):
        """La partie h de l'état (celle que lisent l'acteur et le critique)."""
        return etat[:, :n_caches]


def nombre_de_poids(reseau):
    return sum(p.numel() for p in reseau.parameters())

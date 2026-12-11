"""
DQN — Deep Q-Network (Mnih et al., 2015), version Double DQN (van Hasselt et al., 2016).

    python dqn.py                 # entraînement complet (1 000 000 de pas, ≈ 5 min sur CPU)
    python dqn.py --pas 50000     # entraînement court

Idée : apprendre Q(s, a), le retour attendu en jouant a dans l'état s. L'équation de Bellman dit que
    Q(s, a) = r + γ · max_a' Q(s', a')
On rend le réseau cohérent avec cette égalité en minimisant une FONCTION DE PERTE :
    cible   y = r + γ · Q_cible(s', argmax_a' Q(s', a'))     (0 après s' si l'épisode est terminé)
    perte   L = Huber(Q(s, a) - y)                            moyenne sur un mini-lot
puis RÉTROPROPAGATION (loss.backward()) et un pas d'OPTIMISEUR (Adam).

Les trois astuces qui rendent DQN stable :
  1. mémoire de rejeu : on apprend sur des transitions tirées au hasard dans le passé (données décorrélées) ;
  2. réseau cible : une copie figée de Q, mise à jour toutes les 2 000 itérations, sert à calculer y ;
  3. ε-greedy : avec une probabilité ε on joue au hasard (exploration), sinon l'action de Q maximal.
"""
import argparse
import copy
import csv
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import config as C
from environnement import Mondes, actions_discretes
from reseaux import ReseauQ

ICI = os.path.dirname(os.path.abspath(__file__))


class MemoireRejeu:
    """Tampon circulaire de transitions (s, a, r, s', terminal)."""

    def __init__(self, capacite, n_entree, rng):
        self.obs = np.zeros((capacite, n_entree), dtype=np.float32)
        self.obs_suiv = np.zeros((capacite, n_entree), dtype=np.float32)
        self.action = np.zeros(capacite, dtype=np.int64)
        self.recompense = np.zeros(capacite, dtype=np.float32)
        self.terminal = np.zeros(capacite, dtype=np.float32)
        self.capacite, self.i, self.n = capacite, 0, 0
        self.rng = rng

    def ajouter(self, obs, action, recompense, obs_suiv, terminal):
        k = len(obs)
        idx = (self.i + np.arange(k)) % self.capacite
        self.obs[idx], self.action[idx], self.recompense[idx] = obs, action, recompense
        self.obs_suiv[idx], self.terminal[idx] = obs_suiv, terminal
        self.i = (self.i + k) % self.capacite
        self.n = min(self.n + k, self.capacite)

    def tirer(self, taille):
        idx = self.rng.integers(0, self.n, taille)
        return (torch.from_numpy(self.obs[idx]), torch.from_numpy(self.action[idx]),
                torch.from_numpy(self.recompense[idx]), torch.from_numpy(self.obs_suiv[idx]),
                torch.from_numpy(self.terminal[idx]))


def epsilon(pas, h=C.DQN):
    """Décroissance linéaire de eps_debut à eps_fin sur eps_duree pas."""
    f = min(pas / h["eps_duree"], 1.0)
    return h["eps_debut"] + f * (h["eps_fin"] - h["eps_debut"])


def choisir_actions(reseau, obs, eps, rng):
    """ε-greedy : action aléatoire avec probabilité eps, sinon argmax_a Q(s, a)."""
    with torch.no_grad():
        q = reseau(torch.as_tensor(obs, dtype=torch.float32))
    gloutonnes = q.argmax(dim=1).numpy()
    hasard = rng.random(len(obs)) < eps
    return np.where(hasard, rng.integers(0, C.N_ACTIONS, len(obs)), gloutonnes)


def perte_dqn(reseau, cible, lot, gamma, double=True):
    """Fonction de perte de DQN sur un mini-lot. Renvoie (perte, Q(s,a) moyen)."""
    obs, action, r, obs_suiv, terminal = lot
    q = reseau(obs).gather(1, action[:, None]).squeeze(1)           # Q(s, a) des actions jouées
    with torch.no_grad():                                           # la cible n'est PAS dérivée
        if double:
            a_suiv = reseau(obs_suiv).argmax(dim=1, keepdim=True)   # le réseau choisit...
            q_suiv = cible(obs_suiv).gather(1, a_suiv).squeeze(1)   # ... la cible évalue
        else:
            q_suiv = cible(obs_suiv).max(dim=1).values
        y = r + gamma * (1 - terminal) * q_suiv
    return F.smooth_l1_loss(q, y), q.mean().item()


def entrainer(pas_total=None, graine=C.GRAINE_ALEATOIRE, h=None, journal=None, verbeux=True):
    """Entraîne un ReseauQ. Renvoie (réseau, liste des épisodes terminés, liste des mises à jour)."""
    h = dict(C.DQN, **(h or {}))
    pas_total = pas_total or h["pas_total"]
    torch.manual_seed(graine)
    rng = np.random.default_rng(graine)
    env = Mondes(h["n_mondes"], rng=np.random.default_rng(graine))
    reseau = ReseauQ()
    cible = copy.deepcopy(reseau)
    optimiseur = torch.optim.Adam(reseau.parameters(), lr=h["lr"])
    memoire = MemoireRejeu(h["memoire"], C.N_ENTREES, rng)

    obs = env.reinitialiser()
    episodes, majs = [], []
    n_maj, pas, t0 = 0, 0, time.time()
    while pas < pas_total:
        eps = epsilon(pas, h)
        a = choisir_actions(reseau, obs, eps, rng)
        obs_suiv, r, fini, infos = env.pas(actions_discretes(a))
        # pour un monde qui vient de finir, s' est l'observation finale (avant la remise à zéro) ;
        # seul un épisode TERMINAL (mort) coupe le bootstrap, pas une fin par limite de temps
        memoire.ajouter(obs, a, r, infos["obs_finale"], infos["terminal"])
        obs = obs_suiv
        pas += env.B
        for b in np.flatnonzero(fini):
            episodes.append(dict(pas=pas, graines=int(infos["graines"][b]), duree=int(infos["duree"][b]),
                                 cause=int(infos["cause"][b]), retour=float(infos["retour"][b]), epsilon=eps))
        # apprentissage
        if memoire.n >= h["debut_apprentissage"] and (pas // env.B) % h["maj_tous_les"] == 0:
            perte, q_moy = perte_dqn(reseau, cible, memoire.tirer(h["taille_lot"]), h["gamma"], h["double"])
            optimiseur.zero_grad()
            perte.backward()                                        # rétropropagation
            torch.nn.utils.clip_grad_norm_(reseau.parameters(), h["norme_grad"])
            optimiseur.step()                                       # descente de gradient (Adam)
            n_maj += 1
            if n_maj % h["sync_cible"] == 0:
                cible.load_state_dict(reseau.state_dict())
            if n_maj % 100 == 0:
                majs.append(dict(pas=pas, perte=perte.item(), q_moyen=q_moy))
        if verbeux and pas % 20_000 < env.B and episodes:
            dern = episodes[-50:]
            print(f"pas {pas:7d}  ε={eps:.2f}  graines/épisode={np.mean([e['graines'] for e in dern]):5.1f}  "
                  f"durée={np.mean([e['duree'] for e in dern]):5.0f}  ({time.time() - t0:.0f} s)", flush=True)
    if journal:
        ecrire_csv(journal, episodes)
    return reseau, episodes, majs


def ecrire_csv(chemin, lignes):
    os.makedirs(os.path.dirname(chemin) or ".", exist_ok=True)
    with open(chemin, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(lignes)


def politique_dqn(reseau):
    """Politique gloutonne (sans exploration) utilisable par evaluation.evaluer."""
    def agir(obs):
        with torch.no_grad():
            return actions_discretes(reseau(torch.as_tensor(obs, dtype=torch.float32)).argmax(dim=1).numpy())
    return agir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pas", type=int, default=C.DQN["pas_total"])
    args = ap.parse_args()
    torch.set_num_threads(1)
    t0 = time.time()
    reseau, episodes, majs = entrainer(args.pas, journal=os.path.join(ICI, "resultats", "dqn_episodes.csv"))
    ecrire_csv(os.path.join(ICI, "resultats", "dqn_pertes.csv"), majs)
    torch.save(reseau.state_dict(), os.path.join(ICI, "resultats", "dqn.pt"))
    print(f"terminé en {time.time() - t0:.0f} s -> resultats/dqn.pt")

"""
PPO — Proximal Policy Optimization (Schulman et al., 2017), version acteur-critique « clippée ».

    python ppo.py                 # entraînement complet (2 000 000 de pas)
    python ppo.py --pas 200000    # entraînement court

DQN apprend une VALEUR par action puis en déduit la politique (argmax). PPO apprend directement la
POLITIQUE π(a | s) — une probabilité pour chaque action — par montée de gradient sur la récompense.

Une itération :
  1. collecte : les 16 mondes jouent 128 pas avec la politique actuelle (échantillonnage : exploration naturelle) ;
  2. avantages : A = « cette action a-t-elle fait mieux que prévu ? », estimé avec le critique V(s) (GAE) ;
  3. mise à jour : plusieurs époques de descente de gradient sur la FONCTION DE PERTE
         L = - min(ρ·A, clip(ρ, 1-ε, 1+ε)·A)    (acteur ; ρ = π_nouveau(a|s) / π_ancien(a|s))
             + c_v · (V(s) - retour)²            (critique)
             - c_e · entropie(π)                 (garde de l'exploration)
     Le « clip » empêche la nouvelle politique de trop s'éloigner de celle qui a collecté les données.
"""
import argparse
import os
import time

import numpy as np
import torch

import config as C
from dqn import ecrire_csv
from environnement import Mondes, actions_discretes
from reseaux import ActeurCritique

ICI = os.path.dirname(os.path.abspath(__file__))


def avantages_gae(recompenses, valeurs, valeur_finale, terminaux, gamma, lam):
    """Estimation d'avantage généralisée (Schulman et al., 2016), calculée à rebours.
    recompenses, valeurs, terminaux : (T, B) ; valeur_finale : (B,) = V(s_T)
        δ_t = r_t + γ V(s_{t+1}) (1 - fin_t) - V(s_t)
        A_t = δ_t + γ λ (1 - fin_t) A_{t+1}
    -> avantages (T, B), retours = avantages + valeurs (cibles du critique)"""
    T = len(recompenses)
    A = np.zeros_like(recompenses)
    suite = np.zeros_like(valeur_finale)
    for t in reversed(range(T)):
        v_suiv = valeur_finale if t == T - 1 else valeurs[t + 1]
        non_fini = 1.0 - terminaux[t]
        delta = recompenses[t] + gamma * v_suiv * non_fini - valeurs[t]
        suite = delta + gamma * lam * non_fini * suite
        A[t] = suite
    return A, A + valeurs


def perte_ppo(ac, obs, actions, logp_ancien, avantages, retours, h):
    """Fonction de perte de PPO sur un mini-lot -> (perte totale, dict des composantes)."""
    dist = ac.distribution(obs)
    logp = dist.log_prob(actions)
    ratio = torch.exp(logp - logp_ancien)
    A = (avantages - avantages.mean()) / (avantages.std() + 1e-8)      # avantages normalisés
    perte_acteur = -torch.min(ratio * A, torch.clamp(ratio, 1 - h["clip"], 1 + h["clip"]) * A).mean()
    perte_critique = ((ac.valeur(obs) - retours) ** 2).mean()
    entropie = dist.entropy().mean()
    perte = perte_acteur + h["coef_valeur"] * perte_critique - h["coef_entropie"] * entropie
    return perte, dict(acteur=perte_acteur.item(), critique=perte_critique.item(), entropie=entropie.item(),
                       fraction_clip=((ratio - 1).abs() > h["clip"]).float().mean().item())


def entrainer(pas_total=None, graine=C.GRAINE_ALEATOIRE, h=None, journal=None, verbeux=True,
              classe_mondes=Mondes, fabrique_reseau=ActeurCritique):
    """Entraîne un ActeurCritique. Renvoie (réseau, épisodes terminés, mesures par mise à jour).
    classe_mondes et fabrique_reseau permettent de réutiliser PPO tel quel avec d'autres « yeux »
    et un autre cerveau (étape 4 : image + réseau convolutif)."""
    h = dict(C.PPO, **(h or {}))
    pas_total = pas_total or h["pas_total"]
    torch.manual_seed(graine)
    env = classe_mondes(h["n_mondes"], rng=np.random.default_rng(graine))
    ac = fabrique_reseau()
    optimiseur = torch.optim.Adam(ac.parameters(), lr=h["lr"], eps=1e-5)
    B, T = env.B, h["pas_collecte"]
    obs = env.reinitialiser()
    episodes, majs = [], []
    pas, t0 = 0, time.time()
    while pas < pas_total:
        # ---------------------------------------------------------- 1. collecte
        tampon = {k: [] for k in ("obs", "actions", "logp", "valeurs", "recompenses", "terminaux")}
        for _ in range(T):
            with torch.no_grad():
                x = torch.as_tensor(obs, dtype=torch.float32)
                dist = ac.distribution(x)
                a = dist.sample()
                logp, v = dist.log_prob(a), ac.valeur(x)
            obs_suiv, r, fini, infos = env.pas(actions_discretes(a.numpy()))
            if infos["tronque"].any():
                # fin par limite de temps : ce n'est pas un échec, on « prolonge » avec la valeur estimée
                with torch.no_grad():
                    v_fin = ac.valeur(torch.as_tensor(infos["obs_finale"], dtype=torch.float32)).numpy()
                r = r + h["gamma"] * v_fin * infos["tronque"]
            for k, val in zip(tampon, (obs, a.numpy(), logp.numpy(), v.numpy(), r, fini.astype(np.float32))):
                tampon[k].append(val)
            obs = obs_suiv
            pas += B
            for b in np.flatnonzero(fini):
                episodes.append(dict(pas=pas, graines=int(infos["graines"][b]), duree=int(infos["duree"][b]),
                                     cause=int(infos["cause"][b]), retour=float(infos["retour"][b])))
        tampon = {k: np.array(v, dtype=np.float32) for k, v in tampon.items()}
        # ---------------------------------------------------------- 2. avantages
        with torch.no_grad():
            v_finale = ac.valeur(torch.as_tensor(obs, dtype=torch.float32)).numpy()
        A, retours = avantages_gae(tampon["recompenses"], tampon["valeurs"], v_finale, tampon["terminaux"],
                                   h["gamma"], h["lam"])
        donnees = [torch.as_tensor(x.reshape(B * T, *x.shape[2:])) for x in
                   (tampon["obs"], tampon["actions"], tampon["logp"], A, retours)]
        donnees[1] = donnees[1].long()
        # ---------------------------------------------------------- 3. mise à jour
        for _ in range(h["epoques"]):
            ordre = torch.randperm(B * T)
            for debut in range(0, B * T, h["taille_minilot"]):
                i = ordre[debut:debut + h["taille_minilot"]]
                perte, mesures = perte_ppo(ac, *(d[i] for d in donnees), h)
                optimiseur.zero_grad()
                perte.backward()                                        # rétropropagation
                torch.nn.utils.clip_grad_norm_(ac.parameters(), h["norme_grad"])
                optimiseur.step()                                       # descente de gradient (Adam)
        majs.append(dict(pas=pas, **mesures))
        if verbeux and pas % 100_000 < B * T and episodes:
            dern = episodes[-100:]
            print(f"pas {pas:8d}  graines/épisode={np.mean([e['graines'] for e in dern]):5.1f}  "
                  f"durée={np.mean([e['duree'] for e in dern]):5.0f}  entropie={mesures['entropie']:.2f}  "
                  f"({time.time() - t0:.0f} s)", flush=True)
    if journal:
        ecrire_csv(journal, episodes)
    return ac, episodes, majs


def politique_ppo(ac, stochastique=False):
    """Politique utilisable par evaluation.evaluer : action la plus probable (ou tirée au sort)."""
    def agir(obs):
        with torch.no_grad():
            dist = ac.distribution(torch.as_tensor(obs, dtype=torch.float32))
            a = dist.sample() if stochastique else dist.probs.argmax(dim=1)
        return actions_discretes(a.numpy())
    return agir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pas", type=int, default=C.PPO["pas_total"])
    args = ap.parse_args()
    torch.set_num_threads(1)
    t0 = time.time()
    ac, episodes, majs = entrainer(args.pas, journal=os.path.join(ICI, "resultats", "ppo_episodes.csv"))
    ecrire_csv(os.path.join(ICI, "resultats", "ppo_pertes.csv"), majs)
    torch.save(ac.state_dict(), os.path.join(ICI, "resultats", "ppo.pt"))
    print(f"terminé en {time.time() - t0:.0f} s -> resultats/ppo.pt")

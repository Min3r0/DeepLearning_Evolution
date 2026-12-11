"""
PPO récurrent (avec mémoire) et ses témoins sans mémoire, dans le monde à saisons.

    python ppo_memoire.py --agent gru         # PPO + GRU (mémoire), 3 000 000 de pas
    python ppo_memoire.py --agent lstm        # PPO + LSTM
    python ppo_memoire.py --agent mlp         # témoin SANS mémoire : le MLP de l'étape 3 (32 entrées)
    python ppo_memoire.py --agent fenetre     # témoin mémoire COURTE : MLP sur les 4 dernières observations
    python ppo_memoire.py --agent oracle      # témoin « oracle » : MLP qui connaît la direction de l'oasis fertile
    python ppo_memoire.py --agent gru --pas 300000   # entraînement court

Les témoins sans mémoire utilisent TELS QUELS la boucle PPO et le réseau de l'étape 3 (comme l'étape 4).
Les agents récurrents demandent trois changements dans PPO (le reste est identique : GAE, perte « clippée », Adam) :

  1. collecte : on transmet l'état caché d'un pas au suivant, et on le note au début de chaque séquence ;
  2. mini-lots de SÉQUENCES : on ne peut plus mélanger les transitions une à une (l'ordre compte).
     Les 16 x 128 transitions d'une collecte sont découpées en 64 séquences de 32 pas consécutifs ;
  3. mise à jour : chaque séquence est REJOUÉE à partir de l'état caché noté pendant la collecte,
     et le gradient remonte le temps sur 32 pas (rétropropagation dans le temps, BPTT, tronquée).
"""
import argparse
import os
import time

import numpy as np
import torch

import config_memoire as M
from dqn import ecrire_csv
from environnement import actions_discretes
from ppo import avantages_gae, entrainer
from reseaux import ActeurCritique
from reseaux_memoire import ActeurCritiqueRecurrent, nombre_de_poids
from saisons import MondesFenetre, MondesOracle, MondesSaisons

C = M.C

# agent -> (mondes, fabrique du réseau, récurrent ?)
AGENTS = {
    "gru": (MondesSaisons, lambda: ActeurCritiqueRecurrent(cellule="gru"), True),
    "lstm": (MondesSaisons, lambda: ActeurCritiqueRecurrent(cellule="lstm"), True),
    "mlp": (MondesSaisons, lambda: ActeurCritique(n_entree=M.N_ENTREES), False),
    "fenetre": (MondesFenetre, lambda: ActeurCritique(n_entree=M.K_FENETRE * M.N_ENTREES), False),
    "oracle": (MondesOracle, lambda: ActeurCritique(n_entree=M.N_ENTREES_ORACLE), False),
}


def perte_ppo_sequences(logits, valeurs, actions, logp_ancien, avantages, retours, h):
    """Même fonction de perte qu'à l'étape 3 (ppo.perte_ppo), calculée sur des séquences déjà déroulées."""
    dist = torch.distributions.Categorical(logits=logits)
    logp = dist.log_prob(actions)
    ratio = torch.exp(logp - logp_ancien)
    A = (avantages - avantages.mean()) / (avantages.std() + 1e-8)
    perte_acteur = -torch.min(ratio * A, torch.clamp(ratio, 1 - h["clip"], 1 + h["clip"]) * A).mean()
    perte_critique = ((valeurs - retours) ** 2).mean()
    entropie = dist.entropy().mean()
    perte = perte_acteur + h["coef_valeur"] * perte_critique - h["coef_entropie"] * entropie
    return perte, dict(acteur=perte_acteur.item(), critique=perte_critique.item(), entropie=entropie.item(),
                       fraction_clip=((ratio - 1).abs() > h["clip"]).float().mean().item())


def entrainer_recurrent(pas_total=None, cellule="gru", graine=C.GRAINE_ALEATOIRE, h=None, journal=None,
                        verbeux=True, classe_mondes=MondesSaisons):
    """PPO avec un acteur-critique récurrent. -> (réseau, épisodes terminés, mesures par mise à jour)"""
    h = dict(M.PPO, **(h or {}))
    pas_total = pas_total or h["pas_total"]
    torch.manual_seed(graine)
    env = classe_mondes(h["n_mondes"], rng=np.random.default_rng(graine))
    ac = ActeurCritiqueRecurrent(cellule=cellule)
    optimiseur = torch.optim.Adam(ac.parameters(), lr=h["lr"], eps=1e-5)
    B, T, L = env.B, h["pas_collecte"], h["longueur_sequence"]
    assert T % L == 0, "pas_collecte doit être un multiple de longueur_sequence"
    obs = env.reinitialiser()
    etat = ac.etat_initial(B)
    debut = np.ones(B, dtype=np.float32)            # le premier pas de chaque monde commence un épisode
    episodes, majs = [], []
    pas, t0 = 0, time.time()
    while pas < pas_total:
        # ---------------------------------------------------------- 1. collecte (l'état caché circule)
        cles = ("obs", "debuts", "etats", "actions", "logp", "valeurs", "recompenses", "terminaux")
        tampon = {k: [] for k in cles}
        for _ in range(T):
            with torch.no_grad():
                x = torch.as_tensor(obs, dtype=torch.float32)
                etat_avant = etat
                logits, v, etat = ac.pas(x, etat, torch.as_tensor(debut))
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
                logp = dist.log_prob(a)
            obs_suiv, r, fini, infos = env.pas(actions_discretes(a.numpy()))
            if infos["tronque"].any():
                # fin par limite de temps : on prolonge avec la valeur estimée de l'observation finale
                with torch.no_grad():
                    _, v_fin, _ = ac.pas(torch.as_tensor(infos["obs_finale"], dtype=torch.float32), etat,
                                         torch.zeros(B))
                r = r + h["gamma"] * v_fin.numpy() * infos["tronque"]
            for k, val in zip(cles, (obs, debut, etat_avant.numpy(), a.numpy(), logp.numpy(), v.numpy(), r,
                                     fini.astype(np.float32))):
                tampon[k].append(val)
            obs, debut = obs_suiv, fini.astype(np.float32)
            pas += B
            for b in np.flatnonzero(fini):
                episodes.append(dict(pas=pas, graines=int(infos["graines"][b]), duree=int(infos["duree"][b]),
                                     cause=int(infos["cause"][b]), retour=float(infos["retour"][b])))
        tampon = {k: np.array(v, dtype=np.float32) for k, v in tampon.items()}     # chacun (T, B, …)
        # ---------------------------------------------------------- 2. avantages (identique à l'étape 3)
        with torch.no_grad():
            _, v_finale, _ = ac.pas(torch.as_tensor(obs, dtype=torch.float32), etat, torch.as_tensor(debut))
        A, retours = avantages_gae(tampon["recompenses"], tampon["valeurs"], v_finale.numpy(), tampon["terminaux"],
                                   h["gamma"], h["lam"])
        tampon["avantages"], tampon["retours"] = A, retours

        # ---------------------------------------------------------- 3. mise à jour sur des SÉQUENCES
        def en_sequences(x):
            """(T, B, …) -> (L, N, …) avec N = B x T / L séquences de L pas consécutifs d'un même monde"""
            x = torch.as_tensor(x)
            x = x.reshape(T // L, L, B, *x.shape[2:]).transpose(0, 1)           # (L, T/L, B, …)
            return x.reshape(L, (T // L) * B, *x.shape[3:])

        seq = {k: en_sequences(tampon[k]) for k in ("obs", "debuts", "actions", "logp", "avantages", "retours")}
        seq["actions"] = seq["actions"].long()
        etats0 = en_sequences(tampon["etats"])[0]                                # état au début de chaque séquence
        N = etats0.shape[0]
        par_lot = max(1, h["taille_minilot"] // L)                              # 512 transitions = 16 séquences
        for _ in range(h["epoques"]):
            ordre = torch.randperm(N)
            for debut_lot in range(0, N, par_lot):
                i = ordre[debut_lot:debut_lot + par_lot]
                logits, valeurs, _ = ac.derouler(seq["obs"][:, i], etats0[i], seq["debuts"][:, i])
                perte, mesures = perte_ppo_sequences(logits, valeurs, seq["actions"][:, i], seq["logp"][:, i],
                                                     seq["avantages"][:, i], seq["retours"][:, i], h)
                optimiseur.zero_grad()
                perte.backward()                                    # rétropropagation DANS LE TEMPS (32 pas)
                torch.nn.utils.clip_grad_norm_(ac.parameters(), h["norme_grad"])
                optimiseur.step()
        majs.append(dict(pas=pas, **mesures))
        if verbeux and pas % 100_000 < B * T and episodes:
            dern = episodes[-100:]
            print(f"pas {pas:8d}  graines/épisode={np.mean([e['graines'] for e in dern]):5.1f}  "
                  f"durée={np.mean([e['duree'] for e in dern]):5.0f}  entropie={mesures['entropie']:.2f}  "
                  f"({time.time() - t0:.0f} s)", flush=True)
    if journal:
        ecrire_csv(journal, episodes)
    return ac, episodes, majs


def entrainer_agent(agent, pas_total=None, graine=C.GRAINE_ALEATOIRE, h=None, journal=None, verbeux=True):
    """Entraîne l'un des cinq agents de l'étape 5. -> (réseau, épisodes, mesures par mise à jour)"""
    mondes, fabrique, recurrent = AGENTS[agent]
    h = dict(M.PPO, **(h or {}))
    if recurrent:
        return entrainer_recurrent(pas_total, cellule=agent, graine=graine, h=h, journal=journal, verbeux=verbeux,
                                   classe_mondes=mondes)
    return entrainer(pas_total or h["pas_total"], graine=graine, h=h, journal=journal, verbeux=verbeux,
                     classe_mondes=mondes, fabrique_reseau=fabrique)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=AGENTS, default="gru")
    ap.add_argument("--pas", type=int, default=M.PPO["pas_total"])
    args = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(M.RESULTATS, exist_ok=True)
    nom = f"ppo_{args.agent}"
    print(f"{nom} : {nombre_de_poids(AGENTS[args.agent][1]()):,} poids".replace(",", " "))
    t0 = time.time()
    ac, episodes, majs = entrainer_agent(args.agent, args.pas, journal=os.path.join(M.RESULTATS, f"{nom}_episodes.csv"))
    ecrire_csv(os.path.join(M.RESULTATS, f"{nom}_pertes.csv"), majs)
    torch.save(ac.state_dict(), os.path.join(M.RESULTATS, f"{nom}.pt"))
    print(f"terminé en {time.time() - t0:.0f} s -> resultats/{nom}.pt")

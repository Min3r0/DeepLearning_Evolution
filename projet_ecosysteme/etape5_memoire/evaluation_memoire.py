"""
Comparaison « avec mémoire » contre « sans mémoire » sur les MÊMES 200 épisodes de test (graine 1000).

    python evaluation_memoire.py     # -> resultats/evaluation.csv

En plus des mesures de l'étape 3 (graines, durée, cause de fin), on sépare le JOUR et la NUIT :
  - graines_jour, graines_nuit : graines mangées pendant les pas de jour, pendant les pas de nuit ;
  - oasis_nuit : part des pas de nuit passés DANS l'oasis (la proie ne la voit pas, mais s'en souvient-elle ?) ;
et l'on suit chaque saison :
  - graines_sK : graines mangées pendant la saison K (1 à 4) ;
  - arrivee_sK : pas écoulés depuis le début de la saison K avant d'entrer dans l'oasis
                 (vide si la proie n'y est jamais entrée ou était morte).
Le jour, mémoire ou pas, tout le monde voit les graines : la mémoire ne peut servir que la nuit.
C'est la signature attendue d'une vraie mémoire.

Test d'« amnésie » : on rejoue l'agent récurrent en EFFAÇANT son état caché à chaque tombée de la nuit.
Si son avantage vient bien de ce qu'il a retenu du jour, il doit le perdre.
"""
import csv
import os

import numpy as np
import torch

import config_memoire as M
from environnement import CAUSES, actions_discretes, charger_cerveaux_etape2
from ppo_memoire import AGENTS
from reseaux import ActeurCritique
from saisons import MondesOracle, MondesSaisons

C = M.C
N_SAISONS = M.NB_SAISONS


# ---------------------------------------------------------------- politiques
# Une « fabrique » reçoit le nombre de mondes et renvoie une fonction (obs, env) -> actions (n, 2).
def fabrique_hasard(graine=0):
    def fabrique(n):
        rng = np.random.default_rng(graine)
        return lambda obs, env: np.stack([rng.uniform(-1, 1, n), rng.uniform(0, 1, n)], axis=1)
    return fabrique


def fabrique_sans_memoire(ac, extraire=None):
    """Réseau sans mémoire (étape 3, témoins) : action la plus probable. extraire : obs -> entrée du réseau."""
    def fabrique(n):
        def agir(obs, env):
            x = obs if extraire is None else extraire(obs)
            with torch.no_grad():
                a = ac.distribution(torch.as_tensor(x, dtype=torch.float32)).probs.argmax(dim=1)
            return actions_discretes(a.numpy())
        return agir
    return fabrique


def fabrique_recurrente(ac, amnesie=False, memoire=None):
    """Réseau récurrent : l'état caché passe d'un pas au suivant. amnesie=True : on l'efface à chaque tombée de la nuit.
    memoire : liste où l'on range h et l'état du monde à chaque pas (pour la sonde de figures_memoire.py)."""
    def fabrique(n):
        etat = [ac.etat_initial(n)]

        def agir(obs, env):
            crepuscule = env.t % M.CYCLE_JOUR == M.CYCLE_JOUR - M.DUREE_NUIT
            debut = (env.t == 0) | (crepuscule if amnesie else False)
            with torch.no_grad():
                logits, _, etat[0] = ac.pas(torch.as_tensor(obs, dtype=torch.float32), etat[0],
                                            torch.as_tensor(debut, dtype=torch.float32))
            if memoire is not None:
                memoire.append(dict(h=ac.memoire(etat[0]).numpy().copy(), obs=np.array(obs, dtype=np.float32),
                                    t=env.t.copy(), pos=env.pos.copy(), angle=env.angle.copy(), oasis=env.oasis.copy()))
            return actions_discretes(logits.argmax(dim=1).numpy())
        return agir
    return fabrique


# ---------------------------------------------------------------- évaluation saison par saison
def evaluer(fabrique, classe_mondes=None, n_episodes=M.EVAL_EPISODES, graine=C.EVAL_GRAINE, trajectoires=False):
    """Joue n_episodes épisodes en parallèle (un par monde, mondes tirés avec la graine donnée).
    -> liste de dicts (un par épisode) avec les mesures globales et saison par saison."""
    classe_mondes = classe_mondes or MondesSaisons
    env = classe_mondes(n_episodes, rng=np.random.default_rng(graine), cerveaux_preds=charger_cerveaux_etape2()[0])
    obs = env.reinitialiser()
    politique = fabrique(n_episodes)
    en_cours = np.ones(n_episodes, dtype=bool)
    resultats = [None] * n_episodes
    par_saison = np.zeros((n_episodes, N_SAISONS), dtype=int)
    jour_nuit = np.zeros((n_episodes, 2), dtype=int)                  # graines mangées [le jour, la nuit]
    nuit_oasis = np.zeros((n_episodes, 2), dtype=int)                 # pas de nuit [dans l'oasis, en tout]
    arrivee = np.full((n_episodes, N_SAISONS), np.nan)
    deja = np.zeros(n_episodes, dtype=int)
    chemins = [[env.pos[b].copy()] for b in range(n_episodes)]
    oasis = [[env.oasis[b].copy()] for b in range(n_episodes)]
    dans = np.linalg.norm(env.pos - env.oasis, axis=1) < M.RAYON_OASIS
    arrivee[dans, 0] = 0
    while en_cours.any():
        oasis_avant, pos_avant = env.oasis.copy(), env.pos.copy()
        obs, r, fini, infos = env.pas(politique(obs, env))
        s = np.minimum((infos["duree"] - 1) // M.DUREE_SAISON, N_SAISONS - 1)     # saison du pas qui vient d'être joué
        for b in np.flatnonzero(en_cours):
            mangees = infos["graines"][b] - deja[b]
            deja[b] = infos["graines"][b]
            par_saison[b, s[b]] += mangees
            jour_nuit[b, int(infos["nuit"][b])] += mangees
            if infos["nuit"][b]:
                p = pos_avant[b] if fini[b] else env.pos[b]
                nuit_oasis[b] += [np.linalg.norm(p - oasis_avant[b]) < M.RAYON_OASIS, 1]
            if fini[b]:
                en_cours[b] = False
                res = dict(episode=int(b), graines=int(infos["graines"][b]), duree=int(infos["duree"][b]),
                           cause=CAUSES[infos["cause"][b]], retour=float(infos["retour"][b]),
                           graines_jour=int(jour_nuit[b, 0]), graines_nuit=int(jour_nuit[b, 1]),
                           oasis_nuit=nuit_oasis[b, 0] / nuit_oasis[b, 1] if nuit_oasis[b, 1] else np.nan)
                for k in range(N_SAISONS):
                    res[f"graines_s{k + 1}"] = int(par_saison[b, k])
                    res[f"arrivee_s{k + 1}"] = arrivee[b, k]
                if trajectoires:
                    res.update(chemin=np.array(chemins[b]), oasis=np.array(oasis[b]))
                resultats[b] = res
            else:
                k = env.t[b] // M.DUREE_SAISON
                if np.isnan(arrivee[b, k]) and np.linalg.norm(env.pos[b] - env.oasis[b]) < M.RAYON_OASIS:
                    arrivee[b, k] = env.t[b] - k * M.DUREE_SAISON
                if trajectoires:
                    chemins[b].append(env.pos[b].copy()); oasis[b].append(env.oasis[b].copy())
    return resultats


def resume(resultats):
    g = np.array([r["graines"] for r in resultats])
    causes = [r["cause"] for r in resultats]
    s = dict(graines=g.mean(), graines_et=g.std(), duree=np.mean([r["duree"] for r in resultats]),
             predation=causes.count("prédation") / len(causes), faim=causes.count("faim") / len(causes),
             survie=causes.count("temps") / len(causes),
             graines_jour=np.mean([r["graines_jour"] for r in resultats]),
             graines_nuit=np.mean([r["graines_nuit"] for r in resultats]),
             oasis_nuit=np.nanmean([r["oasis_nuit"] for r in resultats]))
    for k in range(1, N_SAISONS + 1):
        s[f"graines_s{k}"] = np.mean([r[f"graines_s{k}"] for r in resultats])
        a = np.array([r[f"arrivee_s{k}"] for r in resultats], dtype=float)
        s[f"arrivee_s{k}"] = np.nanmedian(a) if np.isfinite(a).any() else np.nan
    return s


# ---------------------------------------------------------------- chargement des agents entraînés
LIBELLES = {"mlp": "PPO sans mémoire (MLP)", "fenetre": "PPO fenêtre 4 pas", "gru": "PPO mémoire (GRU)",
            "lstm": "PPO mémoire (LSTM)", "oracle": "PPO oracle"}


def charger(agent):
    """Réseau entraîné de resultats/ppo_<agent>.pt"""
    ac = AGENTS[agent][1]()
    ac.load_state_dict(torch.load(os.path.join(M.RESULTATS, f"ppo_{agent}.pt")))
    return ac.eval()


def existe(agent):
    return os.path.exists(os.path.join(M.RESULTATS, f"ppo_{agent}.pt"))


def charger_politiques():
    """Méthodes comparées : hasard, agent de l'étape 3 sans réentraînement, témoins, agents récurrents (et amnésiques)."""
    pols = {"hasard": lambda: evaluer(fabrique_hasard())}
    if os.path.exists(M.MODELE_ETAPE3):
        ac3 = ActeurCritique(); ac3.load_state_dict(torch.load(M.MODELE_ETAPE3))
        pols["PPO étape 3 (tel quel)"] = lambda: evaluer(fabrique_sans_memoire(ac3, lambda o: o[:, :C.N_ENTREES]))
        # l'agent de l'étape 3 dans un monde sans nuit (il voit toujours les graines) : ce que coûte la nuit
        pols["PPO étape 3 (sans nuit)"] = lambda: evaluer(fabrique_sans_memoire(ac3, lambda o: o[:, :C.N_ENTREES]),
                                                          MondesOracle)
    for agent in ("mlp", "fenetre", "gru", "lstm", "oracle"):
        if not existe(agent):
            continue
        ac = charger(agent)
        mondes, _, recurrent = AGENTS[agent]
        if recurrent:
            pols[LIBELLES[agent]] = (lambda a, m: lambda: evaluer(fabrique_recurrente(a), m))(ac, mondes)
            pols[LIBELLES[agent] + " amnésique"] = (
                lambda a, m: lambda: evaluer(fabrique_recurrente(a, amnesie=True), m))(ac, mondes)
        else:
            pols[LIBELLES[agent]] = (lambda a, m: lambda: evaluer(fabrique_sans_memoire(a), m))(ac, mondes)
    return pols


def ecrire(chemin, resultats):
    champs = (["methode", "episode", "graines", "duree", "cause", "retour", "graines_jour", "graines_nuit", "oasis_nuit"]
              + [f"graines_s{k}" for k in range(1, N_SAISONS + 1)] + [f"arrivee_s{k}" for k in range(1, N_SAISONS + 1)])
    with open(chemin, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=champs, lineterminator="\n")
        w.writeheader()
        for methode, res in resultats.items():
            for r in res:
                ligne = {"methode": methode, **{k: r[k] for k in champs[1:]}}
                for k in ligne:
                    if isinstance(ligne[k], float) and np.isnan(ligne[k]):
                        ligne[k] = ""
                w.writerow(ligne)


if __name__ == "__main__":
    torch.set_num_threads(1)
    tous = {}
    print(f"{'méthode':30s} {'graines':>12s} {'jour':>5s} {'nuit':>5s} {'oasis la nuit':>13s} {'mangée':>7s} {'survie':>7s}"
          f"   arrivée dans l'oasis (médiane, S1…S4)")
    for nom, f in charger_politiques().items():
        tous[nom] = f()
        s = resume(tous[nom])
        ar = " ".join(f"{s[f'arrivee_s{k}']:4.0f}" for k in range(1, N_SAISONS + 1))
        print(f"{nom:30s} {s['graines']:6.1f} ± {s['graines_et']:4.1f} {s['graines_jour']:5.1f} {s['graines_nuit']:5.1f} "
              f"{s['oasis_nuit']:13.0%} {s['predation']:7.0%} {s['survie']:7.0%}   {ar}")
    ecrire(os.path.join(M.RESULTATS, "evaluation.csv"), tous)

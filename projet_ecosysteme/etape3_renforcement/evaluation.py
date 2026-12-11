"""
Évaluation d'une politique sur des épisodes de test IDENTIQUES pour toutes les méthodes.

    python evaluation.py          # compare hasard, neuroévolution (étape 2), DQN (et PPO s'il existe)

Une politique est une fonction obs (B, 28) -> actions continues (B, 2).
On joue EVAL_EPISODES épisodes en parallèle (mondes tirés avec la graine EVAL_GRAINE),
sans exploration, et on mesure : graines mangées, durée de survie, cause de fin.
"""
import csv
import os

import numpy as np

import config as C
from environnement import CAUSES, Mondes, charger_cerveaux_etape2, mlp_etape2

ICI = os.path.dirname(os.path.abspath(__file__))


def evaluer(politique, n_episodes=C.EVAL_EPISODES, graine=C.EVAL_GRAINE, predateurs=True, trajectoires=False,
            classe_mondes=Mondes):
    """Joue n_episodes épisodes EN PARALLÈLE (un monde par épisode, tirés avec la graine donnée),
    sans exploration. classe_mondes permet de changer les « yeux » (étape 4 : MondesVision).
    -> liste de dicts (un par épisode) ;
    avec trajectoires=True, chaque dict contient aussi les positions successives de la proie et des prédateurs."""
    cerveaux = charger_cerveaux_etape2()[0] if predateurs else None
    env = classe_mondes(n_episodes, rng=np.random.default_rng(graine), predateurs=predateurs, cerveaux_preds=cerveaux)
    obs = env.reinitialiser()
    en_cours = np.ones(n_episodes, dtype=bool)
    resultats = [None] * n_episodes
    chemins = [[env.pos[b].copy()] for b in range(n_episodes)]
    chemins_pred = [[env.pos_pred[b].copy()] for b in range(n_episodes)]
    graines_debut = env.graines.copy()
    while en_cours.any():
        obs, r, fini, infos = env.pas(politique(obs))
        for b in np.flatnonzero(en_cours):
            if fini[b]:
                en_cours[b] = False
                resultats[b] = dict(episode=int(b), graines=int(infos["graines"][b]), duree=int(infos["duree"][b]),
                                    cause=CAUSES[infos["cause"][b]], retour=float(infos["retour"][b]))
            elif trajectoires:
                chemins[b].append(env.pos[b].copy()); chemins_pred[b].append(env.pos_pred[b].copy())
    if trajectoires:
        for b, res in enumerate(resultats):
            res.update(chemin=np.array(chemins[b]), chemin_pred=np.array(chemins_pred[b]), graines_debut=graines_debut[b])
    return resultats


def resume(resultats):
    g = np.array([r["graines"] for r in resultats])
    d = np.array([r["duree"] for r in resultats])
    causes = [r["cause"] for r in resultats]
    return dict(graines=g.mean(), graines_et=g.std(), duree=d.mean(),
                predation=causes.count("prédation") / len(causes), faim=causes.count("faim") / len(causes),
                survie=causes.count("temps") / len(causes))


# ---------------------------------------------------------------- politiques de référence
def politique_hasard(graine=0):
    rng = np.random.default_rng(graine)
    return lambda obs: np.stack([rng.uniform(-1, 1, len(obs)), rng.uniform(0, 1, len(obs))], axis=1)


def politique_neuroevolution(n_episodes=C.EVAL_EPISODES):
    """Les proies évoluées à l'étape 2 : l'épisode de test k est joué par la proie k (modulo 37)."""
    proies = charger_cerveaux_etape2()[1]
    G = proies[np.arange(n_episodes) % len(proies)]
    return lambda obs: mlp_etape2(G[:len(obs)], obs, 12)


def ecrire(chemin, resultats):
    with open(chemin, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["methode", "episode", "graines", "duree", "cause", "retour"], lineterminator="\n")
        w.writeheader()
        for methode, res in resultats.items():
            for r in res:
                w.writerow({"methode": methode, **{k: r[k] for k in w.fieldnames[1:]}})


def charger_politiques():
    """Politiques disponibles : hasard, neuroévolution, puis les agents entraînés présents dans resultats/."""
    import torch
    pols = {"hasard": lambda: evaluer(politique_hasard()),
            "neuroévolution": lambda: evaluer(politique_neuroevolution())}
    if os.path.exists(os.path.join(ICI, "resultats", "dqn.pt")):
        from dqn import politique_dqn
        from reseaux import ReseauQ
        q = ReseauQ(); q.load_state_dict(torch.load(os.path.join(ICI, "resultats", "dqn.pt")))
        pols["DQN"] = lambda: evaluer(politique_dqn(q))
    if os.path.exists(os.path.join(ICI, "resultats", "ppo.pt")):
        from ppo import politique_ppo
        from reseaux import ActeurCritique
        ac = ActeurCritique(); ac.load_state_dict(torch.load(os.path.join(ICI, "resultats", "ppo.pt")))
        pols["PPO"] = lambda: evaluer(politique_ppo(ac))

        def ppo_tirage():
            torch.manual_seed(C.EVAL_GRAINE)          # le tirage des actions est reproductible
            return evaluer(politique_ppo(ac, stochastique=True))
        pols["PPO (tirage)"] = ppo_tirage
    return pols


if __name__ == "__main__":
    tous = {}
    print(f"{'méthode':16s} {'graines':>12s} {'durée':>7s} {'mangée':>7s} {'faim':>6s} {'survie':>7s}")
    for nom, f in charger_politiques().items():
        tous[nom] = f()
        s = resume(tous[nom])
        print(f"{nom:16s} {s['graines']:6.1f} ± {s['graines_et']:4.1f} {s['duree']:7.0f} "
              f"{s['predation']:7.0%} {s['faim']:6.0%} {s['survie']:7.0%}")
    ecrire(os.path.join(ICI, "resultats", "evaluation.csv"), tous)

"""
Comparaison « capteurs » (étape 3) contre « pixels » (étape 4) sur les MÊMES 50 épisodes de test.

    python evaluation_vision.py     # -> resultats/evaluation.csv

Les mondes de test sont tirés avec la même graine (EVAL_GRAINE = 1000) pour toutes les méthodes :
mêmes positions de départ, mêmes graines, mêmes prédateurs. Seuls les yeux et le cerveau changent.
"""
import os

import torch

import config_vision as V
from environnement import Mondes
from evaluation import ecrire, evaluer, politique_hasard, politique_neuroevolution, resume
from ppo import politique_ppo
from ppo_vision import FABRIQUES
from reseaux import ActeurCritique
from vision import MondesVision

LIBELLES = {"cnn": "PPO pixels (CNN)", "mlp": "PPO pixels (MLP)"}


def charger(reseau):
    """Réseau entraîné de resultats/ppo_<reseau>.pt"""
    ac = FABRIQUES[reseau]()
    ac.load_state_dict(torch.load(os.path.join(V.RESULTATS, f"ppo_{reseau}.pt")))
    return ac.eval()


def charger_politiques():
    """Méthodes comparées : références, agents « capteurs » (étape 3 et témoin 360°), agents « pixels » (étape 4)."""
    pols = {"hasard": lambda: evaluer(politique_hasard()),
            "neuroévolution": lambda: evaluer(politique_neuroevolution())}
    if os.path.exists(V.MODELE_ETAPE3):
        ac3 = ActeurCritique(); ac3.load_state_dict(torch.load(V.MODELE_ETAPE3))
        pols["PPO capteurs (étape 3)"] = lambda: evaluer(politique_ppo(ac3), classe_mondes=Mondes)
    if os.path.exists(os.path.join(V.RESULTATS, "ppo_capteurs360.pt")):     # témoin : 9 rayons tous les 40° (temoin_360.py)
        from temoin_360 import MondesCapteurs360
        ac360 = ActeurCritique(); ac360.load_state_dict(torch.load(os.path.join(V.RESULTATS, "ppo_capteurs360.pt")))
        pols["PPO capteurs 360°"] = lambda: evaluer(politique_ppo(ac360), classe_mondes=MondesCapteurs360)
    for reseau, libelle in LIBELLES.items():
        if os.path.exists(os.path.join(V.RESULTATS, f"ppo_{reseau}.pt")):
            ac = charger(reseau)
            pols[libelle] = (lambda a: lambda: evaluer(politique_ppo(a), classe_mondes=MondesVision))(ac)
    return pols


if __name__ == "__main__":
    tous = {}
    print(f"{'méthode':24s} {'graines':>12s} {'durée':>7s} {'mangée':>7s} {'faim':>6s} {'survie':>7s}")
    for nom, f in charger_politiques().items():
        tous[nom] = f()
        s = resume(tous[nom])
        print(f"{nom:24s} {s['graines']:6.1f} ± {s['graines_et']:4.1f} {s['duree']:7.0f} "
              f"{s['predation']:7.0%} {s['faim']:6.0%} {s['survie']:7.0%}")
    ecrire(os.path.join(V.RESULTATS, "evaluation.csv"), tous)

"""
Entraînement PPO de la proie qui voit en pixels.

    python ppo_vision.py                  # réseau convolutif (CNN), 2 000 000 de pas
    python ppo_vision.py --reseau mlp     # témoin : MLP sur les 3 073 pixels aplatis (sans convolution)
    python ppo_vision.py --pas 200000     # entraînement court

On n'écrit AUCUN nouvel algorithme : c'est la fonction entrainer() de l'étape 3 (collecte, avantages GAE,
perte « clippée », Adam), à qui l'on donne d'autres yeux (MondesVision) et un autre cerveau.
C'est l'intérêt d'une interface commune : l'algorithme ne sait pas ce qu'est une « image ».

Deux cerveaux pour la même image :
    cnn : ActeurCritiqueCNN (≈ 118 000 poids, convolutions partagées)
    mlp : l'ActeurCritique de l'étape 3, mais avec 3 073 entrées (≈ 402 000 poids) — même nombre de couches,
          aucun partage de poids : chaque pixel a ses propres connexions. Il sert de TÉMOIN pour mesurer
          ce qu'apportent les convolutions.
"""
import argparse
import os
import time

import torch

import config_vision as V
from dqn import ecrire_csv
from ppo import entrainer, politique_ppo  # noqa: F401  (politique_ppo est réutilisée par les autres modules)
from reseaux import ActeurCritique
from reseaux_vision import ActeurCritiqueCNN, nombre_de_poids
from vision import MondesVision

FABRIQUES = {
    "cnn": ActeurCritiqueCNN,
    "mlp": lambda: ActeurCritique(n_entree=V.N_ENTREES_VISION),
}


def entrainer_vision(reseau="cnn", pas_total=None, graine=V.C.GRAINE_ALEATOIRE, h=None, journal=None, verbeux=True):
    """PPO de l'étape 3 avec l'observation en pixels. -> (réseau, épisodes, mesures par mise à jour)"""
    return entrainer(pas_total, graine=graine, h=dict(V.PPO, **(h or {})), journal=journal, verbeux=verbeux,
                     classe_mondes=MondesVision, fabrique_reseau=FABRIQUES[reseau])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reseau", choices=FABRIQUES, default="cnn")
    ap.add_argument("--pas", type=int, default=V.PPO["pas_total"])
    args = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(V.RESULTATS, exist_ok=True)
    nom = f"ppo_{args.reseau}"
    print(f"{nom} : {nombre_de_poids(FABRIQUES[args.reseau]()):,} poids".replace(",", " "))
    t0 = time.time()
    ac, episodes, majs = entrainer_vision(args.reseau, args.pas,
                                          journal=os.path.join(V.RESULTATS, f"{nom}_episodes.csv"))
    ecrire_csv(os.path.join(V.RESULTATS, f"{nom}_pertes.csv"), majs)
    torch.save(ac.state_dict(), os.path.join(V.RESULTATS, f"{nom}.pt"))
    print(f"terminé en {time.time() - t0:.0f} s -> resultats/{nom}.pt")

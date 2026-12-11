"""
Expérience témoin : les capteurs de l'étape 3, mais répartis tout autour de la proie.

    python temoin_360.py          # PPO, 2 000 000 de pas, ≈ 5 min CPU -> resultats/ppo_capteurs360.pt

Pourquoi ? L'image de l'étape 4 ne diffère pas des rayons que par la FORME de l'information :
  - elle couvre 360° (les rayons : 240°, la proie ne voit pas derrière elle) ;
  - elle voit à travers les rochers (vue de dessus) ;
  - elle montre TOUTES les graines du carré, pas seulement la plus proche sur chacun des 9 rayons.
Pour savoir si le gain vient du CNN ou simplement de « voir derrière soi », on réentraîne l'agent à capteurs
avec ses 9 rayons répartis RÉGULIÈREMENT sur 360° (tous les 40°, de -160° à +160°)
au lieu de 240° (tous les 30°, de -120° à +120°).
Même réseau (28 -> 64 -> 64 -> 6), même PPO, même graine.
"""
import os
import time

import numpy as np
import torch

import config_vision as V
from dqn import ecrire_csv
from environnement import Mondes
from ppo import entrainer

CHAMP_360 = np.radians(320)          # de -160° à +160° : 9 rayons tous les 40°, soit un tour complet (9 x 40° = 360°)


class MondesCapteurs360(Mondes):
    """Mondes de l'étape 3 dont les 9 rayons de la proie sont répartis tout autour d'elle (tous les 40°)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.offsets = np.linspace(-CHAMP_360 / 2, CHAMP_360 / 2, V.C.PROIE["nb_rayons"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    os.makedirs(V.RESULTATS, exist_ok=True)
    t0 = time.time()
    ac, episodes, majs = entrainer(V.PPO["pas_total"], h=V.PPO, classe_mondes=MondesCapteurs360,
                                   journal=os.path.join(V.RESULTATS, "ppo_capteurs360_episodes.csv"))
    ecrire_csv(os.path.join(V.RESULTATS, "ppo_capteurs360_pertes.csv"), majs)
    torch.save(ac.state_dict(), os.path.join(V.RESULTATS, "ppo_capteurs360.pt"))
    print(f"terminé en {time.time() - t0:.0f} s -> resultats/ppo_capteurs360.pt")

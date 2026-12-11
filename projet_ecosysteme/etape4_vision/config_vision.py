"""
Paramètres de l'étape 4 — Vision par pixels (réseau convolutif, CNN).

À l'étape 3, la proie voyait le monde à travers 28 nombres PRÉPARÉS À LA MAIN :
9 rayons qui mesurent la proximité d'une graine, d'un obstacle ou d'un prédateur, plus l'énergie.
À l'étape 4, on retire cette « ingénierie des capteurs » : la proie reçoit une petite IMAGE
du monde autour d'elle, et c'est un RÉSEAU CONVOLUTIF qui doit apprendre seul à y repérer
ce qui compte (où sont les graines, d'où vient le danger).

Tout le reste est identique à l'étape 3 : même monde (graine 42), mêmes prédateurs évolués à l'étape 2,
mêmes 6 actions, mêmes récompenses, même algorithme PPO, mêmes 50 épisodes de test.
On réutilise donc directement les modules de l'étape 3 (environnement, ppo, evaluation) :
ce fichier ajoute le dossier de l'étape 3 au chemin d'import.
"""
import os
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
ETAPE3 = os.path.join(os.path.dirname(ICI), "etape3_renforcement")
if ETAPE3 not in sys.path:
    sys.path.append(ETAPE3)   # à la fin : les modules de l'étape 4 restent prioritaires (main.py)

import config as C  # noqa: E402  (config de l'étape 3 : monde, proie, actions, récompenses, PPO)

# ---------------------------------------------------------------- L'image vue par la proie
# Vue « de dessus », centrée sur la proie et tournée avec elle : le haut de l'image est toujours
# devant la proie (vue ÉGOCENTRIQUE). Elle couvre un carré de 320 x 320 unités du monde,
# soit 160 unités de chaque côté : la portée des rayons de l'étape 3.
TAILLE_IMAGE = 32                         # 32 x 32 pixels
COTE_VUE = 2 * C.PROIE["portee"]          # 320 unités du monde
TAILLE_PIXEL = COTE_VUE / TAILLE_IMAGE    # 10 unités par pixel (une graine fait 12 unités de diamètre)
CANAUX = ["graines", "obstacles", "prédateurs"]   # comme les canaux R, V, B d'une photo
N_CANAUX = len(CANAUX)
N_PIXELS = N_CANAUX * TAILLE_IMAGE * TAILLE_IMAGE  # 3 072 valeurs
N_ENTREES_VISION = N_PIXELS + 1                    # + l'énergie, qui ne se « voit » pas = 3 073

# ---------------------------------------------------------------- Le réseau convolutif
# image 3 x 32 x 32
#   -> conv 4x4, pas 2, 16 filtres   -> 16 x 15 x 15     (petits motifs : un point, un bord)
#   -> conv 3x3, pas 2, 32 filtres   -> 32 x  7 x  7     (motifs plus grands, plus abstraits)
#   -> conv 3x3, pas 1, 32 filtres   -> 32 x  5 x  5     (= 800 nombres)
#   -> + énergie -> couche dense 801 -> 128 -> acteur (6 probabilités) et critique (1 valeur)
CNN = dict(
    filtres=(16, 32, 32),
    noyaux=(4, 3, 3),
    pas=(2, 2, 1),
    n_dense=128,
)

# ---------------------------------------------------------------- PPO (mêmes réglages qu'à l'étape 3)
PPO = dict(C.PPO)                         # 16 mondes, 2 000 000 de pas, γ = 0,99, clip 0,2, Adam 3e-4…

RESULTATS = os.path.join(ICI, "resultats")
MODELE_ETAPE3 = os.path.join(ETAPE3, "resultats", "ppo.pt")    # l'agent PPO « capteurs » de l'étape 3

"""
Paramètres de l'étape 5 — Mémoire et saisons (réseau récurrent : GRU, LSTM).

Aux étapes 3 et 4, tout ce dont la proie avait besoin pour bien agir était VISIBLE à l'instant présent :
une graine en vue, un prédateur en vue. Un réseau SANS MÉMOIRE (MLP, CNN) suffisait.
À l'étape 5, le monde a une dynamique temporelle et une information CACHÉE :

  - SAISONS : les graines poussent dans une OASIS ; tous les 250 pas, elles fanent et une nouvelle oasis
    fleurit ailleurs (4 saisons par épisode de 1 000 pas). Il faut la chercher à chaque saison ;
  - NUITS : chaque cycle de 100 pas finit par 40 pas de nuit. La nuit, la proie ne voit plus les graines
    (le canal « graine » de ses 9 rayons est éteint) ; elle voit toujours les rochers, les murs et les prédateurs,
    et elle sait qu'il fait nuit (une entrée « lumière »).

La nuit, une proie SANS MÉMOIRE ne sait plus où sont les graines qu'elle voyait l'instant d'avant.
Une proie AVEC MÉMOIRE peut continuer vers elles et rester dans l'oasis. C'est ce que l'on mesure,
en comptant séparément les graines mangées le jour et la nuit.

Pourquoi des nuits plutôt que des souvenirs d'une saison à l'autre ? Deux premiers essais demandaient
de se souvenir d'une oasis 200 à 400 pas plus tard : la mémoire n'a pas été apprise (voir la note de l'étape).
Un souvenir n'est appris que si le gradient relie le moment où l'on mémorise à celui où l'on s'en sert.

On réutilise les modules de l'étape 3 (environnement, PPO, évaluation) : ce fichier ajoute
le dossier de l'étape 3 au chemin d'import, comme à l'étape 4.
"""
import os
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
ETAPE3 = os.path.join(os.path.dirname(ICI), "etape3_renforcement")
if ETAPE3 not in sys.path:
    sys.path.append(ETAPE3)   # à la fin : les modules de l'étape 5 restent prioritaires (main.py)

import config as C  # noqa: E402  (config de l'étape 3 : monde, proie, prédateurs, actions, récompenses, PPO)

# ---------------------------------------------------------------- Saisons et oasis
DUREE_SAISON = 250               # pas par saison : 4 saisons dans un épisode de 1 000 pas
NB_SAISONS = C.DUREE_EPISODE // DUREE_SAISON
RAYON_OASIS = 110                # les graines de l'oasis poussent dans un disque de ce rayon
NB_GRAINES_OASIS = 12            # graines présentes en même temps dans l'oasis
NB_GRAINES_SAUVAGES = 4          # graines éparpillées dans toute l'arène (elles ne fanent pas)
MARGE_OASIS = 140                # distance minimale entre le centre d'une oasis et un mur
ECART_OASIS = 250                # la nouvelle oasis est à plus de 250 unités de la précédente

# ---------------------------------------------------------------- Jour et nuit
CYCLE_JOUR = 100                 # un jour complet : 60 pas de jour puis 40 pas de nuit
DUREE_NUIT = 40

# ---------------------------------------------------------------- Ce que perçoit la proie
# Les 28 capteurs de l'étape 3 (9 rayons x [graine, obstacle, prédateur] + énergie), canal graine éteint la nuit,
# + la lumière (1 le jour, 0 la nuit).
N_ENTREES = C.N_ENTREES + 1      # 29

# Témoin « fenêtre » : un MLP qui voit les K dernières observations (mémoire courte, fixe)
K_FENETRE = 4
# Témoin « oracle » : un MLP qui voit les graines même la nuit. Il n'a rien à retenir : c'est une borne haute.
N_ENTREES_ORACLE = N_ENTREES

# ---------------------------------------------------------------- Le réseau récurrent
# obs (29) -> dense 64 (tanh) = x -> cellule récurrente 64 (GRU ou LSTM) = h -> [x, h] -> acteur (6) et critique (1)
N_CACHES = 64
CELLULES = ("gru", "lstm")

# ---------------------------------------------------------------- PPO
# Mêmes réglages qu'à l'étape 3, plus la longueur des séquences pour la rétropropagation dans le temps
# (BPTT) : le gradient remonte au plus 64 pas en arrière (une nuit en dure 40), mais la mémoire elle-même
# dure tout l'épisode.
PPO = dict(C.PPO, pas_total=5_000_000, longueur_sequence=64)

# ---------------------------------------------------------------- Évaluation
# 200 épisodes de test (au lieu de 50 aux étapes 3 et 4), toujours à partir de la graine 1 000 :
# les écarts entre agents sont ici de l'ordre d'une graine, il faut plus d'épisodes pour les distinguer du hasard.
EVAL_EPISODES = 200

RESULTATS = os.path.join(ICI, "resultats")
MODELE_ETAPE3 = os.path.join(ETAPE3, "resultats", "ppo.pt")   # l'agent PPO « capteurs » de l'étape 3

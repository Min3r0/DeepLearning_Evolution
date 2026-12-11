"""
Paramètres de l'étape 3 — Apprentissage par renforcement (DQN puis PPO).

Changement de paradigme par rapport aux étapes 1 et 2 :
  - plus de population ni d'évolution : UNE proie apprend pendant sa « vie »
    (en réalité des milliers d'épisodes) grâce à des RÉCOMPENSES ;
  - les poids du réseau sont corrigés par DESCENTE DE GRADIENT (PyTorch, rétropropagation),
    alors qu'aux étapes 1 et 2 ils étaient seulement mutés puis sélectionnés.

Le monde est le même : arène 900 x 900, trois rochers, graines, et des prédateurs dont le
cerveau a été ÉVOLUÉ à l'étape 2 (ils sont figés : ils n'apprennent plus).
"""

# ---------------------------------------------------------------- Monde (identique à l'étape 2)
LARGEUR = 900
HAUTEUR = 900
ROCHERS = [
    (260, 260, 55),
    (640, 330, 70),
    (360, 650, 60),
]
RAYON_GRAINE = 6
GRAINE_ALEATOIRE = 42

# Une seule proie par monde : on garde une densité de graines constante
# (une graine mangée repousse aussitôt ailleurs), comme à l'étape 1.
NB_GRAINES = 40

# ---------------------------------------------------------------- La proie qui apprend
# Corps et yeux identiques à ceux des proies de l'étape 2 : 9 rayons sur 240°,
# 3 canaux par rayon (graine, obstacle, prédateur) + énergie = 28 entrées.
PROIE = dict(
    rayon=8,
    vitesse_max=3.0,
    rotation_max=0.30,
    nb_rayons=9,
    champ_vision=4.2,      # ≈ 240°
    portee=160.0,
    energie_initiale=1.0,
    energie_max=2.0,
    cout_base=0.0015,
    cout_mouvement=0.0015,
    gain_repas=0.40,
)
N_ENTREES = 3 * PROIE["nb_rayons"] + 1     # 28

# ---------------------------------------------------------------- Prédateurs (cerveaux de l'étape 2, figés)
PREDATEUR = dict(
    rayon=11,
    vitesse_max=3.4,
    rotation_max=0.13,
    nb_rayons=7,
    champ_vision=1.4,      # ≈ 80°
    portee=260.0,
    nb_caches=12,
)
NB_PREDATEURS = 2
CERVEAUX_ETAPE2 = "resultats/cerveaux_etape2.npz"   # extraits de ../etape2_predateurs/resultats/etat_final.npz

# ---------------------------------------------------------------- Actions
# DQN a besoin d'un ensemble FINI d'actions : 3 directions x 2 allures = 6 actions.
# Chaque action est traduite en (rotation ∈ [-1, 1], vitesse ∈ [0, 1]), comme la sortie du MLP de l'étape 2.
ACTIONS = [
    (-1.0, 0.3), (0.0, 0.3), (1.0, 0.3),    # lent  : gauche, tout droit, droite
    (-1.0, 1.0), (0.0, 1.0), (1.0, 1.0),    # rapide: gauche, tout droit, droite
]
NOMS_ACTIONS = ["lent ←", "lent ↑", "lent →", "vite ←", "vite ↑", "vite →"]
N_ACTIONS = len(ACTIONS)

# ---------------------------------------------------------------- Épisodes et récompenses
DUREE_EPISODE = 1000            # pas maximum par épisode
RECOMPENSE_GRAINE = 1.0         # +1 par graine mangée
PENALITE_MORT = -5.0            # mangée par un prédateur ou morte de faim (≈ 5 graines perdues)

# ---------------------------------------------------------------- Réseaux (PyTorch)
N_CACHES = 64                   # 28 -> 64 -> 64 -> sorties (ReLU)

# ---------------------------------------------------------------- DQN
DQN = dict(
    n_mondes=8,                 # mondes simulés en parallèle (plus de données par seconde)
    pas_total=1_000_000,        # pas de temps cumulés sur tous les mondes (≈ 5 min sur CPU)
    gamma=0.99,                 # facteur d'actualisation : horizon ≈ 1 / (1 - γ) = 100 pas
    lr=5e-4,                    # taux d'apprentissage de l'optimiseur Adam
    taille_lot=128,             # transitions par mise à jour (mini-lot tiré dans la mémoire)
    memoire=100_000,            # capacité de la mémoire de rejeu
    debut_apprentissage=5_000,  # on remplit d'abord la mémoire au hasard
    maj_tous_les=1,             # une descente de gradient à chaque pas des 8 mondes (8 transitions nouvelles)
    sync_cible=2_000,           # copie réseau -> réseau cible toutes les N mises à jour
    eps_debut=1.0,              # ε-greedy : exploration 100 % au départ...
    eps_fin=0.05,               # ... puis 5 %
    eps_duree=150_000,          # pas pour passer de eps_debut à eps_fin (décroissance linéaire)
    double=True,                # Double DQN : le réseau choisit, la cible évalue (réduit la surestimation)
    norme_grad=10.0,            # écrêtage de la norme du gradient
)

# ---------------------------------------------------------------- Évaluation
EVAL_EPISODES = 50              # épisodes de test, toujours les mêmes graines
EVAL_GRAINE = 1000              # graine du premier épisode de test

# ---------------------------------------------------------------- PPO
PPO = dict(
    n_mondes=16,                # mondes simulés en parallèle
    pas_total=2_000_000,        # pas de temps cumulés sur tous les mondes
    pas_collecte=128,           # pas par monde avant chaque mise à jour (16 x 128 = 2 048 transitions)
    gamma=0.99,                 # facteur d'actualisation
    lam=0.95,                   # λ de l'estimation d'avantage généralisée (GAE)
    epoques=4,                  # passages sur chaque collecte
    taille_minilot=512,
    clip=0.2,                   # le ratio π_nouveau / π_ancien est maintenu dans [0,8 ; 1,2]
    coef_valeur=0.5,            # poids de la perte du critique
    coef_entropie=0.01,         # bonus d'entropie : garde un peu d'exploration
    lr=3e-4,
    norme_grad=0.5,
)

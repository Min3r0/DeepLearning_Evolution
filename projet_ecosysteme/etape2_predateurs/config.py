"""
Paramètres de l'étape 2 — Proies et prédateurs.

Différence majeure avec l'étape 1 : il n'y a PLUS de générations synchronisées.
Chaque créature naît, mange, se reproduit (si elle a assez d'énergie) et meurt
quand elle veut. L'évolution n'a plus de « fitness » explicite : les cerveaux qui
laissent le plus de descendants se répandent, c'est tout.
"""

# ---------------------------------------------------------------- Monde
LARGEUR = 900
HAUTEUR = 900
# La prairie : une graine mangée disparaît. Le sol en produit un nombre FIXE par pas.
# C'est cette production qui limite le nombre de proies que le monde peut nourrir.
GRAINES_MAX = 150         # nombre maximal de graines au sol
GRAINES_INITIALES = 100   # graines présentes au départ
PRODUCTION_GRAINES = 0.75 # graines produites par pas (0,75 = 3 graines tous les 4 pas)
RAYON_GRAINE = 6
ROCHERS = [
    (260, 260, 55),
    (640, 330, 70),
    (360, 650, 60),
]
GRAINE_ALEATOIRE = 42
INTRODUCTION_PREDATEURS = 2000   # pas de temps où les prédateurs arrivent (les proies apprennent d'abord à manger)

# ---------------------------------------------------------------- Espèces
# Chaque espèce a ses propres réglages. On s'inspire de la nature :
#  - les proies ont un grand champ de vision (yeux sur les côtés) mais voient moins loin ;
#  - les prédateurs voient loin et étroit (yeux de face), vont un peu plus vite mais tournent moins bien.
PROIE = dict(
    nom="proie",
    n_initial=60,
    n_max=160,             # capacité des tableaux (population maximale)
    n_min=8,               # en dessous : « immigration » de clones mutés pour éviter l'extinction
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
    gain_repas=0.40,       # énergie apportée par une graine
    seuil_repro=1.6,       # énergie nécessaire pour se reproduire
    energie_enfant=0.8,    # énergie transmise à l'enfant (retirée au parent)
    age_maturite=150,      # âge minimal pour se reproduire
    age_max=3000,          # mort de vieillesse (± 20 % au hasard)
    nb_caches=12,
)

PREDATEUR = dict(
    nom="prédateur",
    n_initial=8,
    n_max=60,
    n_min=3,
    rayon=11,
    vitesse_max=3.4,
    rotation_max=0.13,
    nb_rayons=7,
    champ_vision=1.4,      # ≈ 80°
    portee=260.0,
    energie_initiale=1.5,
    energie_max=3.0,
    cout_base=0.0030,
    cout_mouvement=0.0020,
    gain_repas=1.0,        # énergie apportée par une proie
    seuil_repro=2.4,
    energie_enfant=1.2,
    age_maturite=300,
    age_max=4500,
    digestion=120,         # pas pendant lesquels un prédateur qui vient de manger ne peut pas remanger
    nb_caches=12,
)

# ---------------------------------------------------------------- Mutation (reproduction asexuée)
PROBA_MUTATION = 0.10      # proba qu'un poids de l'enfant soit muté
FORCE_MUTATION = 0.20      # écart-type du bruit gaussien

# ---------------------------------------------------------------- Mesures
PERIODE_MESURE = 50        # on enregistre les statistiques tous les N pas

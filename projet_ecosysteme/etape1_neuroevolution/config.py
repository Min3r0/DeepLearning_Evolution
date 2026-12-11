"""
Paramètres de l'étape 1 — Neuroévolution.

Tout ce qui est réglable se trouve ici : modifie une valeur, relance, observe.
Chaque paramètre est commenté avec son effet attendu.
"""

# ---------------------------------------------------------------- Monde
LARGEUR = 800            # taille de l'arène (pixels / unités du monde)
HAUTEUR = 800
NB_NOURRITURE = 70       # nombre de graines présentes en permanence (réapparaissent quand mangées)
RAYON_NOURRITURE = 6
ROCHERS = [              # obstacles circulaires (x, y, rayon) — mettre [] pour une arène vide
    (250, 250, 55),
    (560, 330, 70),
    (330, 590, 60),
]

# ---------------------------------------------------------------- Créatures
NB_CREATURES = 60        # taille de la population
RAYON_CREATURE = 9
VITESSE_MAX = 3.0        # unités par pas de temps
ROTATION_MAX = 0.25      # radians par pas de temps (≈ 14°)
ENERGIE_INITIALE = 1.0
ENERGIE_PAR_GRAINE = 0.45
COUT_BASE = 0.0015       # énergie perdue à chaque pas, même immobile (métabolisme)
COUT_MOUVEMENT = 0.0015  # énergie perdue en plus, proportionnelle à la vitesse
ENERGIE_MAX = 2.0

# ---------------------------------------------------------------- Capteurs (la « vision »)
NB_RAYONS = 7            # rayons répartis dans le champ de vision
CHAMP_VISION = 2.1       # ouverture totale en radians (≈ 120°)
PORTEE_VISION = 180.0    # longueur d'un rayon

# ---------------------------------------------------------------- Cerveau (MLP)
# entrées = 2 valeurs par rayon (proximité nourriture, proximité obstacle) + énergie
NB_ENTREES = 2 * NB_RAYONS + 1
NB_CACHES = 12           # neurones de la couche cachée
NB_SORTIES = 2           # [rotation, vitesse]

# ---------------------------------------------------------------- Évolution
DUREE_GENERATION = 1200  # pas de temps max par génération
TAUX_ELITE = 0.10        # fraction des meilleurs recopiés tels quels
TAILLE_TOURNOI = 3       # sélection par tournoi : on tire k individus, le meilleur devient parent
PROBA_CROISEMENT = 0.7   # proba de mélanger deux parents (sinon clone d'un parent)
PROBA_MUTATION = 0.10    # proba qu'un gène (un poids) soit muté
FORCE_MUTATION = 0.25    # écart-type du bruit gaussien ajouté
GRAINE_ALEATOIRE = 42    # pour la reproductibilité (None = aléatoire)

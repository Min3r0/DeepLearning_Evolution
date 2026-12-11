"""
Extrait les cerveaux évolués de l'étape 2 (écosystème final, t = 60 000, graine 42).

    python extraire_cerveaux.py      # -> resultats/cerveaux_etape2.npz

  - « predateurs » : les prédateurs vivants (MLP 15 -> 12 -> 2), adversaires FIGÉS de la proie qui apprend ;
  - « proies »     : les proies vivantes (MLP 28 -> 12 -> 2), référence « neuroévolution » pour la comparaison.
Les proies de l'étape 2 ont exactement les mêmes yeux (28 entrées) que la proie de l'étape 3 :
on peut donc les faire jouer dans le même environnement et comparer évolution et renforcement.
"""
import os

import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(ICI, "..", "etape2_predateurs", "resultats", "etat_final.npz")
CIBLE = os.path.join(ICI, "resultats", "cerveaux_etape2.npz")


def extraire(source=SOURCE, cible=CIBLE):
    d = np.load(source)
    preds = d["preds_genomes"][d["preds_vivant"]]
    proies = d["proies_genomes"][d["proies_vivant"]]
    os.makedirs(os.path.dirname(cible), exist_ok=True)
    np.savez_compressed(cible, predateurs=preds, proies=proies, t=d["t"])
    return preds, proies


if __name__ == "__main__":
    p, q = extraire()
    print(f"{len(p)} prédateurs ({p.shape[1]} poids) et {len(q)} proies ({q.shape[1]} poids) -> {CIBLE}")

"""
Duels entre époques : la « course aux armements » (hypothèse de la Reine Rouge).

Pendant la simulation longue, l'état complet est sauvegardé tous les 10 000 pas (fossiles/).
On fait ensuite s'affronter des PROIES d'une époque i contre des PRÉDATEURS d'une époque j,
dans une arène neutre, sans reproduction ni immigration :
    30 proies tirées au hasard dans le fossile i   vs   6 prédateurs tirés dans le fossile j
    pendant 1 500 pas -> on compte la fraction de proies mangées.

Lecture de la matrice :
    - en descendant une colonne (prédateurs fixes, proies de plus en plus récentes) :
      si les proies évoluent vers la fuite, la fraction mangée doit BAISSER ;
    - en avançant sur une ligne (proies fixes, prédateurs de plus en plus récents) :
      si les prédateurs s'améliorent, la fraction mangée doit MONTER.

    python duels.py --resultats resultats --assets ../../docs/assets
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as C
from monde import Ecosysteme

N_PROIES, N_PREDS, DUREE, REPETITIONS = 30, 6, 1500, 3


def tirer(fossile, espece, n, rng):
    viv = np.flatnonzero(fossile[f"{espece}_vivant"])
    choix = rng.choice(viv, n, replace=len(viv) < n)
    return fossile[f"{espece}_genomes"][choix]


def duel(g_proies, g_preds, rng):
    eco = Ecosysteme(rng)
    Q, P = eco.proies, eco.preds
    Q.vivant[:] = False
    Q.fonder(N_PROIES); Q.genomes[:N_PROIES] = g_proies
    P.fonder(N_PREDS); P.genomes[:N_PREDS] = g_preds
    for E in (Q, P):
        E.reproduction = False
        E.actif = False                       # pas d'immigration
        E.age_max[:] = 10 ** 9                # pas de mort de vieillesse pendant le duel
    eco.t = C.INTRODUCTION_PREDATEURS + 1     # les prédateurs sont déjà là
    for _ in range(DUREE):
        eco.pas()
    return Q.morts["prédation"] / N_PROIES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resultats", default="resultats")
    ap.add_argument("--assets", default=os.path.join("..", "..", "docs", "assets"))
    args = ap.parse_args()
    fichiers = sorted(glob.glob(os.path.join(args.resultats, "fossiles", "t*.npz")),
                      key=lambda f: int(re.findall(r"t(\d+)", f)[-1]))
    epoques = [int(re.findall(r"t(\d+)", f)[-1]) for f in fichiers]
    fossiles = [np.load(f) for f in fichiers]
    n = len(fossiles)
    M = np.zeros((n, n))
    rng = np.random.default_rng(123)
    for i in range(n):
        for j in range(n):
            M[i, j] = np.mean([duel(tirer(fossiles[i], "proies", N_PROIES, rng),
                                    tirer(fossiles[j], "preds", N_PREDS, rng), rng)
                               for _ in range(REPETITIONS)])
            print(f"proies t={epoques[i]:6d} vs prédateurs t={epoques[j]:6d} : {100 * M[i, j]:5.1f} % mangées",
                  flush=True)
    np.savetxt(os.path.join(args.resultats, "duels.csv"), M, delimiter=",", fmt="%.4f",
               header="lignes = époque des proies, colonnes = époque des prédateurs ; époques : "
                      + " ".join(map(str, epoques)))

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(100 * M, cmap="Reds", origin="upper")
    ax.set_xticks(range(n)); ax.set_xticklabels([f"{e // 1000}k" for e in epoques])
    ax.set_yticks(range(n)); ax.set_yticklabels([f"{e // 1000}k" for e in epoques])
    ax.set_xlabel("époque des PRÉDATEURS (pas)"); ax.set_ylabel("époque des PROIES (pas)")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{100 * M[i, j]:.0f}", ha="center", va="center",
                    color="white" if M[i, j] > M.max() * 0.6 else "black", fontsize=9)
    ax.set_title(f"Duels entre époques : % de proies mangées\n({N_PROIES} proies vs {N_PREDS} prédateurs, "
                 f"{DUREE} pas, moyenne de {REPETITIONS})")
    fig.colorbar(im, ax=ax, label="% mangées")
    fig.tight_layout()
    fig.savefig(os.path.join(args.assets, "eco2_duels.png"), dpi=130)
    print("Figure : eco2_duels.png")


if __name__ == "__main__":
    main()

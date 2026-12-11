"""
Simulation longue SANS affichage : laisse l'écosystème évoluer et enregistre tout.

    python simulation_longue.py                    # 60 000 pas (≈ 10-20 min selon le PC)
    python simulation_longue.py --pas 20000 --sortie resultats_court

Fichiers produits dans le dossier de sortie :
    stats.csv          une ligne tous les PERIODE_MESURE pas : populations, générations,
                       naissances, morts par cause, immigrants, graines au sol, réflexes (tous les 500 pas)
    fossiles/t<pas>.npz    état complet de l'écosystème tous les 10 000 pas (pour les duels entre époques)
    etat_final.npz     état final (à recharger dans main.py avec --charger)
    film.npz           positions des créatures sur les 3 000 derniers pas (1 image / 10 pas) pour le GIF
"""
import argparse
import csv
import os
import time

import numpy as np

import config as C
from mesures import mesurer
from monde import Ecosysteme


def ligne_stats(eco):
    Q, P = eco.proies, eco.preds
    s = {"t": eco.t, "proies": Q.n, "predateurs": P.n, "graines_sol": int(eco.graine_active.sum())}
    for nom, E in (("proies", Q), ("pred", P)):
        v = E.vivant
        s[f"gen_moy_{nom}"] = float(E.generation[v].mean()) if v.any() else np.nan
        s[f"gen_max_{nom}"] = int(E.generation[v].max()) if v.any() else 0
        s[f"lignees_{nom}"] = int(len(np.unique(E.lignee[v]))) if v.any() else 0
        s[f"energie_moy_{nom}"] = float(E.energie[v].mean()) if v.any() else np.nan
        s[f"naissances_{nom}"] = E.naissances
        s[f"immigrants_{nom}"] = E.immigrants
        for cause, k in E.morts.items():
            s[f"morts_{cause}_{nom}"] = k
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pas", type=int, default=60000)
    ap.add_argument("--sortie", default="resultats")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.sortie, "fossiles"), exist_ok=True)

    eco = Ecosysteme()
    lignes, film = [], []
    cles_reflexes = ["proie_attirance_graine", "proie_fuite", "proie_acceleration_danger", "proie_vitesse",
                     "pred_poursuite", "pred_acceleration_proie", "pred_vitesse"]
    t0 = time.time()
    while eco.t < args.pas:
        eco.pas()
        if eco.t % C.PERIODE_MESURE == 0:
            s = ligne_stats(eco)
            m = mesurer(eco) if eco.t % 500 == 0 else {}
            for k in cles_reflexes:
                s[k] = m.get(k, np.nan)
            lignes.append(s)
        if eco.t % 10000 == 0:
            eco.sauver(os.path.join(args.sortie, "fossiles", f"t{eco.t}.npz"))
        if eco.t > args.pas - 3000 and eco.t % 10 == 0:
            film.append((eco.proies.pos.copy(), eco.proies.vivant.copy(),
                         eco.preds.pos.copy(), eco.preds.vivant.copy(), eco.graines[eco.graine_active].copy()))
        if eco.t % 2000 == 0:
            s = lignes[-1]
            print(f"t={eco.t:6d} | proies {s['proies']:3d} (gén. moy {s['gen_moy_proies']:5.1f}) "
                  f"| prédateurs {s['predateurs']:3d} (gén. moy {s['gen_moy_pred']:5.1f}) "
                  f"| graines {s['graines_sol']:3d} | {time.time() - t0:6.0f}s", flush=True)

    with open(os.path.join(args.sortie, "stats.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0].keys()))
        w.writeheader()
        w.writerows(lignes)
    eco.sauver(os.path.join(args.sortie, "etat_final.npz"))
    np.savez_compressed(os.path.join(args.sortie, "film.npz"),
                        proies_pos=np.array([f[0] for f in film]), proies_viv=np.array([f[1] for f in film]),
                        preds_pos=np.array([f[2] for f in film]), preds_viv=np.array([f[3] for f in film]),
                        graines=np.array([np.pad(f[4], ((0, C.GRAINES_MAX - len(f[4])), (0, 0)),
                                                 constant_values=-100) for f in film]))
    print(f"Terminé en {time.time() - t0:.0f}s. Résultats dans « {args.sortie}/ »")


if __name__ == "__main__":
    main()

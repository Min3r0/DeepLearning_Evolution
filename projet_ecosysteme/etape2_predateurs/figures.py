"""
Figures de documentation de l'étape 2 (préfixe eco2_) à partir de simulation_longue.py.

    python figures.py --resultats resultats --assets ../../docs/assets

    eco2_populations.png   proies, prédateurs, graines au cours du temps
    eco2_phase.png         diagramme de phase proies / prédateurs (boucles de Lotka-Volterra)
    eco2_reflexes.png      évolution des comportements (attirance graine, fuite, poursuite)
    eco2_generations.png   générations moyennes et nombre de lignées fondatrices survivantes
    eco2_film.gif          animation des 3 000 derniers pas
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

import config as C

JAUNE, ROUGE, VERT = "#d9a400", "#d0402f", "#3a9d5d"


def lire(chemin):
    with open(chemin, encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    return {k: np.array([float(l[k]) if l[k] not in ("", "nan") else np.nan for l in lignes]) for k in lignes[0]}


def fig_populations(S, sortie):
    t = S["t"] / 1000
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    a1.plot(t, S["proies"], color=JAUNE, lw=1.4, label="proies")
    a1.plot(t, S["predateurs"], color=ROUGE, lw=1.4, label="prédateurs")
    a1.axvline(C.INTRODUCTION_PREDATEURS / 1000, color="k", ls=":", lw=1)
    a1.text(C.INTRODUCTION_PREDATEURS / 1000, a1.get_ylim()[1] * 0.92, " arrivée des prédateurs", fontsize=8)
    # immigrations (filet de sécurité) : marquées en bas
    for nom, col in (("immigrants_proies", JAUNE), ("immigrants_pred", ROUGE)):
        sauts = np.flatnonzero(np.diff(S[nom]) > 0)
        a1.scatter(t[sauts + 1], np.zeros(len(sauts)) - 3, marker="|", color=col, s=40)
    a1.set_ylabel("individus"); a1.legend(loc="upper right"); a1.grid(alpha=.3)
    a1.set_title("Dynamique des populations (traits en bas = immigrations de secours)")
    a2.plot(t, S["graines_sol"], color=VERT, lw=1.2)
    a2.set_ylabel("graines au sol"); a2.set_xlabel("temps (milliers de pas)"); a2.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(sortie, dpi=120); plt.close(fig)


def fig_phase(S, sortie, coupure=30000):
    """Diagramme de phase en deux périodes (avant / après `coupure`), avec le sens de rotation mesuré
    par l'aire signée (formule du lacet) : > 0 = anti-horaire, comme prévu par Lotka-Volterra."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    debut = C.INTRODUCTION_PREDATEURS + 1000
    for ax, (a, b) in zip(axes, ((debut, coupure), (coupure, S["t"].max() + 1))):
        m = (S["t"] >= a) & (S["t"] < b)
        x, y = S["proies"][m], S["predateurs"][m]
        aire = 0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])
        sc = ax.scatter(x, y, c=S["t"][m] / 1000, cmap="viridis", s=7)
        ax.plot(x, y, color="grey", lw=.4, alpha=.6)
        sens = "anti-horaire" if aire > 0 else "horaire"
        ax.set_title(f"t = {a // 1000}k à {int(b) // 1000}k pas\n"
                     f"variabilité proies {x.std() / x.mean():.2f}, prédateurs {y.std() / y.mean():.2f} · sens : {sens}")
        ax.set_xlabel("proies"); ax.grid(alpha=.3)
        fig.colorbar(sc, ax=ax, label="temps (milliers de pas)")
    axes[0].set_ylabel("prédateurs")
    fig.suptitle("Diagramme de phase proies / prédateurs (variabilité = écart-type / moyenne)")
    fig.tight_layout(); fig.savefig(sortie, dpi=120); plt.close(fig)


def lisser(x, k=5):
    ok = ~np.isnan(x)
    x, idx = x[ok], np.flatnonzero(ok)
    if len(x) < k:
        return idx, x
    return idx[k // 2: len(x) - k // 2], np.convolve(x, np.ones(k) / k, mode="valid")


def fig_reflexes(S, sortie):
    t = S["t"] / 1000
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.4))
    for nom, col, lab in (("proie_attirance_graine", VERT, "proies : attirance vers les graines"),
                          ("proie_fuite", JAUNE, "proies : fuite (négatif = se détourne)"),
                          ("pred_poursuite", ROUGE, "prédateurs : poursuite des proies")):
        i, y = lisser(S[nom])
        a1.plot(t[i], y, color=col, lw=2, label=lab)
    a1.axhline(0, color="k", lw=.6); a1.axvline(C.INTRODUCTION_PREDATEURS / 1000, color="k", ls=":", lw=1)
    a1.set_ylim(-1, 1); a1.set_xlabel("temps (milliers de pas)"); a1.set_ylabel("corrélation angle → rotation")
    a1.set_title("Réflexes d'orientation (moyenne de la population)"); a1.legend(fontsize=8); a1.grid(alpha=.3)
    for nom, col, lab in (("proie_vitesse", JAUNE, "proies : vitesse au repos"),
                          ("proie_acceleration_danger", "#8a6d00", "proies : accélération quand un prédateur est vu"),
                          ("pred_vitesse", ROUGE, "prédateurs : vitesse au repos"),
                          ("pred_acceleration_proie", "#7a1d12", "prédateurs : accélération quand une proie est vue")):
        i, y = lisser(S[nom])
        a2.plot(t[i], y, color=col, lw=2, label=lab, ls="--" if "accel" in nom else "-")
    a2.axhline(0, color="k", lw=.6)
    a2.set_xlabel("temps (milliers de pas)"); a2.set_ylabel("sortie « vitesse » (0 … 1)")
    a2.set_title("Vitesse et réaction"); a2.legend(fontsize=7); a2.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(sortie, dpi=120); plt.close(fig)


def fig_generations(S, sortie):
    t = S["t"] / 1000
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    a1.plot(t, S["gen_moy_proies"], color=JAUNE, lw=2, label="proies")
    a1.plot(t, S["gen_moy_pred"], color=ROUGE, lw=2, label="prédateurs")
    a1.set_xlabel("temps (milliers de pas)"); a1.set_ylabel("génération moyenne")
    a1.set_title("Nombre de générations écoulées"); a1.legend(); a1.grid(alpha=.3)
    a2.plot(t, S["lignees_proies"], color=JAUNE, lw=2, label="proies")
    a2.plot(t, S["lignees_pred"], color=ROUGE, lw=2, label="prédateurs")
    a2.set_yscale("log"); a2.set_xlabel("temps (milliers de pas)"); a2.set_ylabel("lignées fondatrices vivantes")
    a2.set_title("Diversité : combien de « familles » d'origine survivent"); a2.legend(); a2.grid(alpha=.3, which="both")
    fig.tight_layout(); fig.savefig(sortie, dpi=120); plt.close(fig)


def gif(chemin_film, sortie, taille=440, pas_image=2):
    F = np.load(chemin_film)
    s = taille / C.LARGEUR
    images = []
    for k in range(0, len(F["proies_pos"]), pas_image):
        im = Image.new("RGB", (taille, taille), (30, 36, 44))
        d = ImageDraw.Draw(im)
        for (x, y, r) in C.ROCHERS:
            d.ellipse([(x - r) * s, (y - r) * s, (x + r) * s, (y + r) * s], fill=(92, 98, 108))
        for (x, y) in F["graines"][k]:
            if x > 0:
                d.ellipse([x * s - 1.5, y * s - 1.5, x * s + 1.5, y * s + 1.5], fill=(110, 220, 120))
        for (x, y), v in zip(F["proies_pos"][k], F["proies_viv"][k]):
            if v:
                d.ellipse([x * s - 3, y * s - 3, x * s + 3, y * s + 3], fill=(240, 200, 70))
        for (x, y), v in zip(F["preds_pos"][k], F["preds_viv"][k]):
            if v:
                d.ellipse([x * s - 5, y * s - 5, x * s + 5, y * s + 5], fill=(235, 80, 70))
        d.text((6, 4), f"proies {int(F['proies_viv'][k].sum())}  prédateurs {int(F['preds_viv'][k].sum())}",
               fill=(230, 230, 230))
        images.append(im)
    images[0].save(sortie, save_all=True, append_images=images[1:], duration=60, loop=0, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resultats", default="resultats")
    ap.add_argument("--assets", default=os.path.join("..", "..", "docs", "assets"))
    args = ap.parse_args()
    os.makedirs(args.assets, exist_ok=True)
    S = lire(os.path.join(args.resultats, "stats.csv"))
    fig_populations(S, os.path.join(args.assets, "eco2_populations.png"))
    fig_phase(S, os.path.join(args.assets, "eco2_phase.png"))
    fig_reflexes(S, os.path.join(args.assets, "eco2_reflexes.png"))
    fig_generations(S, os.path.join(args.assets, "eco2_generations.png"))
    gif(os.path.join(args.resultats, "film.npz"), os.path.join(args.assets, "eco2_film.gif"))
    print("Figures écrites dans", args.assets)


if __name__ == "__main__":
    main()

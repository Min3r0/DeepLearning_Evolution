"""
Génère les figures de documentation à partir des résultats de entrainement.py.

    python figures.py --resultats resultats --assets ../../docs/assets

Figures produites (préfixe eco1_) :
    eco1_courbes.png          évolution des graines (max / moyenne / médiane) et des survivants
    eco1_trajectoires.png     trajectoires : population de la génération 0 vs population finale
    eco1_maturation.png       réflexe d'orientation et vitesse du champion, génération par génération
    eco1_reflexes.png         « ce que le cerveau a appris » : rotation en réponse à une graine vue sur chaque rayon
    eco1_gen0.gif / eco1_genfinale.gif   animations du comportement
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
from cerveau import genomes_aleatoires, propagation_avant
from simulation import evaluer_generation


def lire_stats(chemin):
    with open(chemin, encoding="utf-8") as f:
        return [{k: float(v) for k, v in ligne.items()} for ligne in csv.DictReader(f)]


def fig_courbes(stats, sortie):
    g = [s["generation"] for s in stats]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    a1.plot(g, [s["graines_max"] for s in stats], label="meilleure créature", color="#d9a400")
    a1.plot(g, [s["graines_moyenne"] for s in stats], label="moyenne de la population", color="#2f7fd8", lw=2)
    a1.set_xlabel("génération"); a1.set_ylabel("graines mangées en 1200 pas")
    a1.set_title("La population apprend à se nourrir"); a1.grid(alpha=.3); a1.legend()
    a2.plot(g, [s["survivants_fin"] for s in stats], color="#3a9d5d", lw=2)
    a2.set_ylim(0, C.NB_CREATURES + 2)
    a2.set_xlabel("génération"); a2.set_ylabel(f"créatures vivantes à la fin (/{C.NB_CREATURES})")
    a2.set_title("Survie en fin de génération"); a2.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(sortie, dpi=130); plt.close(fig)


def dessiner_axes_monde(ax, titre):
    ax.set_xlim(0, C.LARGEUR); ax.set_ylim(C.HAUTEUR, 0); ax.set_aspect("equal")
    ax.set_facecolor("#20262e"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(titre)
    for (x, y, r) in C.ROCHERS:
        ax.add_patch(plt.Circle((x, y), r, color="#5c626c"))


def fig_trajectoires(pop0, popf, sortie, n_suivies=8, n_pas=500):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, pop, titre in ((axes[0], pop0, "Génération 0 (cerveaux aléatoires)"),
                           (axes[1], popf, "Génération finale (après évolution)")):
        rng = np.random.default_rng(7)
        monde, histo = evaluer_generation(pop, rng, trajectoires=True)
        histo = histo[:n_pas]
        P = np.array([h[0] for h in histo])                       # (T, N, 2)
        dessiner_axes_monde(ax, f"{titre}\n{monde.graines.sum()} graines mangées au total "
                                f"en {monde.t} pas — traces : {n_pas} premiers pas")
        nour = histo[-1][2]
        ax.scatter(nour[:, 0], nour[:, 1], s=10, color="#6edc78")
        couleurs = plt.cm.tab10(np.arange(n_suivies))
        for k in range(n_suivies):
            ax.plot(P[:, k, 0], P[:, k, 1], color=couleurs[k], lw=1.2, alpha=.9)
            ax.scatter(*P[-1, k], color=couleurs[k], s=25, zorder=3)
    fig.tight_layout(); fig.savefig(sortie, dpi=110); plt.close(fig)


def fig_reflexes(champion0, championf, sortie):
    """Pour chaque rayon k : on place une graine (proximité 0,6) sur ce seul rayon et on lit la rotation."""
    angles = np.degrees(np.linspace(-C.CHAMP_VISION / 2, C.CHAMP_VISION / 2, C.NB_RAYONS))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    largeur = (angles[1] - angles[0]) * 0.38
    for decal, g, nom, col in ((-largeur / 2, champion0, "champion gén. 0", "#999999"),
                               (largeur / 2, championf, "champion final", "#2f7fd8")):
        X = np.zeros((C.NB_RAYONS, C.NB_ENTREES))
        X[np.arange(C.NB_RAYONS), np.arange(C.NB_RAYONS)] = 0.6   # graine vue sur le rayon k
        X[:, -1] = 0.5                                            # énergie moyenne
        act, _ = propagation_avant(np.repeat(g[None], C.NB_RAYONS, 0), X)
        ax.bar(angles + decal, act[:, 0], width=largeur, color=col, label=nom)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xlabel("angle du rayon qui voit la graine (°)  — négatif = à gauche")
    ax.set_ylabel("sortie « rotation »  (−1 gauche … +1 droite)")
    ax.set_title("Réflexe appris : se tourner vers la graine")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(sortie, dpi=130); plt.close(fig)


def indicateurs_cerveau(genome):
    """Deux mesures du comportement d'un cerveau, sans simulation :
    - réflexe : corrélation entre l'angle du rayon qui voit une graine et la rotation produite
      (+1 = tourne parfaitement vers la graine, 0 = aucun lien)
    - vitesse : vitesse moyenne demandée dans ces situations (0 … 1)
    """
    angles = np.linspace(-1, 1, C.NB_RAYONS)
    X = np.zeros((C.NB_RAYONS, C.NB_ENTREES))
    X[np.arange(C.NB_RAYONS), np.arange(C.NB_RAYONS)] = 0.6
    X[:, -1] = 0.5
    act, _ = propagation_avant(np.repeat(genome[None], C.NB_RAYONS, 0), X)
    return float(np.corrcoef(angles, act[:, 0])[0, 1]), float(act[:, 1].mean())


def fig_maturation(champions, sortie):
    mes = np.array([indicateurs_cerveau(g) for g in champions])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(mes[:, 0], color="#2f7fd8", lw=2, label="réflexe d'orientation (corrélation angle → rotation)")
    ax.plot(mes[:, 1], color="#d9a400", lw=2, label="vitesse demandée (0 … 1)")
    ax.set_ylim(-0.3, 1.05); ax.axhline(0, color="k", lw=.6)
    ax.set_xlabel("génération"); ax.set_title("Maturation du cerveau du champion de chaque génération")
    ax.grid(alpha=.3); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(sortie, dpi=130); plt.close(fig)
    return mes


def gif(pop, sortie, n_pas=450, pas_image=3, taille=420):
    rng = np.random.default_rng(11)
    _, histo = evaluer_generation(pop, rng, trajectoires=True)
    s = taille / C.LARGEUR
    images = []
    for t in range(0, min(n_pas, len(histo)), pas_image):
        pos, vivant, nour = histo[t]
        im = Image.new("RGB", (taille, taille), (32, 38, 46))
        d = ImageDraw.Draw(im)
        for (x, y, r) in C.ROCHERS:
            d.ellipse([(x - r) * s, (y - r) * s, (x + r) * s, (y + r) * s], fill=(92, 98, 108))
        for (x, y) in nour:
            d.ellipse([x * s - 2, y * s - 2, x * s + 2, y * s + 2], fill=(110, 220, 120))
        for (x, y), v in zip(pos, vivant):
            col = (240, 200, 60) if v else (80, 80, 84)
            d.ellipse([x * s - 4, y * s - 4, x * s + 4, y * s + 4], fill=col)
        d.text((6, 4), f"t = {t}", fill=(230, 230, 230))
        images.append(im)
    images[0].save(sortie, save_all=True, append_images=images[1:], duration=50, loop=0, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resultats", default="resultats")
    ap.add_argument("--assets", default="figures")
    args = ap.parse_args()
    os.makedirs(args.assets, exist_ok=True)
    stats = lire_stats(os.path.join(args.resultats, "stats.csv"))
    champions = np.load(os.path.join(args.resultats, "champions.npz"))["champions"]
    popf = np.load(os.path.join(args.resultats, "population_finale.npz"))["genomes"]
    pop0 = genomes_aleatoires(C.NB_CREATURES, np.random.default_rng(C.GRAINE_ALEATOIRE))

    fig_courbes(stats, os.path.join(args.assets, "eco1_courbes.png"))
    fig_trajectoires(pop0, popf, os.path.join(args.assets, "eco1_trajectoires.png"))
    fig_reflexes(champions[0], champions[-1], os.path.join(args.assets, "eco1_reflexes.png"))
    mes = fig_maturation(champions, os.path.join(args.assets, "eco1_maturation.png"))
    with open(os.path.join(args.resultats, "indicateurs_champions.csv"), "w", encoding="utf-8") as f:
        f.write("generation,reflexe,vitesse\n")
        for g, (r, v) in enumerate(mes):
            f.write(f"{g},{r:.3f},{v:.3f}\n")
    gif(pop0, os.path.join(args.assets, "eco1_gen0.gif"))
    gif(popf, os.path.join(args.assets, "eco1_genfinale.gif"))
    print("Figures écrites dans", args.assets)


if __name__ == "__main__":
    main()

"""
Figures de documentation de l'étape 4 (préfixe eco4_), à partir des fichiers de resultats/.

    python figures_vision.py --assets ../../docs/assets

    eco4_vue.png            ce que voit la proie : le monde autour d'elle et les 3 canaux de son image
    eco4_apprentissage.png  graines par épisode pendant l'entraînement : capteurs (étape 3) / CNN / MLP sur pixels
    eco4_comparaison.png    toutes les méthodes sur les mêmes 50 épisodes de test
    eco4_filtres.png        les 16 filtres appris par la 1re convolution et leurs cartes d'activation
    eco4_saillance.png      « où regarde le réseau » : gradient de la décision par rapport à chaque pixel
    eco4_reflexes.png       action choisie selon la direction d'une graine ou d'un prédateur placé seul dans l'image
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import config_vision as V  # noqa: E402
from evaluation_vision import LIBELLES, charger  # noqa: E402
from vision import GRILLE, MondesVision  # noqa: E402

C = V.C
RES3 = os.path.join(V.ETAPE3, "resultats")
COULEURS = {"hasard": "#9aa0a6", "neuroévolution": "#3a9d5d", "PPO capteurs (étape 3)": "#c0502f",
            "PPO capteurs 360°": "#e08a5c", "PPO pixels (CNN)": "#6a3fb5", "PPO pixels (MLP)": "#2f9fb0"}
COURTS = {"hasard": "hasard", "neuroévolution": "neuro-\névolution", "PPO capteurs (étape 3)": "PPO\ncapteurs 240°",
          "PPO capteurs 360°": "PPO\ncapteurs 360°",
          "PPO pixels (CNN)": "PPO\npixels CNN", "PPO pixels (MLP)": "PPO\npixels MLP"}


def lire(chemin):
    with open(chemin, encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    return {k: np.array([l[k] if k in ("cause", "methode") else float(l[k]) for l in lignes]) for k in lignes[0]}


def moyenne_glissante(x, n=200):
    n = min(n, max(1, len(x) // 5))
    return np.convolve(x, np.ones(n) / n, mode="valid")


def image_rgb(image):
    """(3, n, n) -> image couleur (n, n, 3) : graines en vert, obstacles en gris, prédateurs en rouge."""
    g, o, p = image
    rgb = np.stack([0.55 * o + p, 0.55 * o + 0.85 * g, 0.55 * o + 0.3 * g], axis=-1)
    return np.clip(rgb, 0, 1)


def monde_exemple(graine=C.EVAL_GRAINE, pas=120):
    """Un monde de test après quelques pas de l'agent CNN (ou en ligne droite s'il n'existe pas)."""
    env = MondesVision(1, rng=np.random.default_rng(graine))
    obs = env.reinitialiser()
    try:
        from ppo import politique_ppo
        pol = politique_ppo(charger("cnn"))
    except FileNotFoundError:
        def pol(o):
            return np.array([[0.1, 1.0]])
    for _ in range(pas):
        obs, *_ = env.pas(pol(obs))
    return env, obs


def dessiner_monde(ax, env, b=0, cadre=True):
    for (cx, cy, cr) in C.ROCHERS:
        ax.add_patch(plt.Circle((cx, cy), cr, color="#8a8f98"))
    ax.scatter(*env.graines[b].T, s=10, color="#3a9d5d")
    for p in range(env.P):
        ax.add_patch(plt.Circle(env.pos_pred[b, p], C.PREDATEUR["rayon"], color="#d0402f"))
    ax.add_patch(plt.Circle(env.pos[b], C.PROIE["rayon"], color="#e0b000", zorder=3))
    if cadre:                                     # le carré vu par la proie, tourné avec elle
        a, h = env.angle[b], V.COTE_VUE / 2
        u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        coins = [env.pos[b] + s1 * h * u + s2 * h * v for s1, s2 in ((1, -1), (1, 1), (-1, 1), (-1, -1), (1, -1))]
        ax.plot(*np.array(coins).T, color="#6a3fb5", lw=1.5)
        ax.annotate("", env.pos[b] + 60 * u, env.pos[b], arrowprops=dict(arrowstyle="->", color="#6a3fb5", lw=1.5))
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])


def fig_vue(sortie):
    env, _ = monde_exemple()
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.9), gridspec_kw=dict(width_ratios=[1.4, 1, 1, 1, 1]))
    dessiner_monde(axes[0], env)
    c = env.pos[0]
    axes[0].set_xlim(c[0] - 260, c[0] + 260); axes[0].set_ylim(c[1] + 260, c[1] - 260)
    axes[0].set_title("Le monde (carré violet = champ de vision,\nflèche = direction de la proie)", fontsize=10)
    axes[1].imshow(image_rgb(env.image[0]), interpolation="nearest")
    axes[1].set_title("Image reçue (32 × 32, 3 canaux)\nhaut = devant la proie", fontsize=10)
    for ax, k in zip(axes[2:], range(3)):
        ax.imshow(env.image[0, k], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"canal {k} : {V.CANAUX[k]}", fontsize=10)
    for ax in axes[1:]:
        ax.plot(V.TAILLE_IMAGE / 2 - .5, V.TAILLE_IMAGE / 2 - .5, marker="^", color="#e0b000", ms=8)
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(sortie, dpi=120); plt.close(fig)


def fig_apprentissage(sortie):
    fig, ax = plt.subplots(figsize=(11, 4.8))
    courbes = [("PPO capteurs (étape 3)", os.path.join(RES3, "ppo_episodes.csv")),
               ("PPO capteurs 360°", os.path.join(V.RESULTATS, "ppo_capteurs360_episodes.csv"))]
    courbes += [(LIBELLES[r], os.path.join(V.RESULTATS, f"ppo_{r}_episodes.csv")) for r in LIBELLES]
    for nom, chemin in courbes:
        if os.path.exists(chemin):
            E = lire(chemin)
            g = moyenne_glissante(E["graines"])
            ax.plot(E["pas"][len(E["pas"]) - len(g):] / 1e6, g, color=COULEURS[nom], lw=1.8, label=nom)
    chemin = os.path.join(V.RESULTATS, "evaluation.csv")
    if os.path.exists(chemin):
        E = lire(chemin)
        for nom in ("hasard", "neuroévolution"):
            m = E["graines"][E["methode"] == nom].mean()
            ax.axhline(m, color=COULEURS[nom], ls="--", lw=1.2, label=f"{nom} (test) : {m:.1f}")
    ax.set_xlabel("pas de temps d'entraînement (millions, cumulés sur les 16 mondes)")
    ax.set_ylabel("graines mangées par épisode")
    ax.set_title("Courbes d'apprentissage de PPO selon les yeux et le cerveau (moyenne glissante sur 200 épisodes)")
    ax.grid(alpha=.3); ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(sortie, dpi=120); plt.close(fig)


def fig_comparaison(sortie):
    E = lire(os.path.join(V.RESULTATS, "evaluation.csv"))
    methodes = [m for m in COULEURS if m in set(E["methode"])]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6))
    for i, m in enumerate(methodes):
        g = E["graines"][E["methode"] == m]
        err = g.std() / np.sqrt(len(g))
        a1.bar(i, g.mean(), color=COULEURS[m], yerr=err, capsize=4)
        a1.text(i, g.mean() + err + 0.3, f"{g.mean():.1f}", ha="center")
        causes, bas = E["cause"][E["methode"] == m], 0
        for cause, col in (("temps", "#3a9d5d"), ("prédation", "#d0402f"), ("faim", "#d9a400")):
            f = np.mean(causes == cause)
            a2.bar(i, f, bottom=bas, color=col)
            if f > 0.06:
                a2.text(i, bas + f / 2, f"{f:.0%}", ha="center", va="center", color="white", fontsize=9)
            bas += f
    for a in (a1, a2):
        a.set_xticks(range(len(methodes))); a.set_xticklabels([COURTS[m] for m in methodes], fontsize=9)
    a1.set_title(f"Graines mangées par épisode ({len(g)} épisodes de test identiques)")
    a2.set_title("Comment finit l'épisode")
    a2.legend(["survit 1 000 pas", "mangée", "morte de faim"], loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(sortie, dpi=120); plt.close(fig)


def fig_filtres(sortie):
    ac = charger("cnn")
    conv = ac.encodeur.convolutions[0]
    W = conv.weight.detach().numpy()                          # (16, 3, 4, 4)
    env, obs = monde_exemple()
    with torch.no_grad():
        image, _ = ac.encodeur.images(torch.as_tensor(obs))
        cartes = torch.relu(conv(image))[0].numpy()           # (16, 15, 15)
    n = W.shape[0]
    fig, axes = plt.subplots(5, n, figsize=(1.05 * n, 6.2))
    lim = np.abs(W).max()
    for k in range(n):
        for c in range(3):
            axes[c, k].imshow(W[k, c], cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
        axes[3, k].imshow(image_rgb(np.clip(W[k] / lim, 0, 1)), interpolation="nearest")
        axes[4, k].imshow(cartes[k], cmap="magma", interpolation="nearest")
        axes[0, k].set_title(f"f{k}", fontsize=8)
    for i, t in enumerate(["graines", "obstacles", "prédateurs", "poids > 0\n(couleur)", "activation\nsur l'exemple"]):
        axes[i, 0].set_ylabel(t, fontsize=8)
    for a in axes.ravel():
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Les 16 filtres 4 × 4 de la 1re convolution (rouge = poids positif, bleu = négatif) "
                 "et leurs cartes d'activation (15 × 15) sur l'image de eco4_vue.png", fontsize=10)
    fig.tight_layout(); fig.savefig(sortie, dpi=120); plt.close(fig)


def saillance(ac, obs):
    """|∂ log π(a* | s) / ∂ pixel| pour l'action choisie a* -> (3, n, n)"""
    x = torch.as_tensor(obs[:1]).clone().requires_grad_(True)
    logits = ac.acteur(ac.encodeur(x))
    a = logits.argmax(dim=1)
    torch.log_softmax(logits, dim=1)[0, a].sum().backward()
    return x.grad[0, :V.N_PIXELS].abs().reshape(V.N_CANAUX, V.TAILLE_IMAGE, V.TAILLE_IMAGE).numpy(), int(a)


def fig_saillance(sortie, pas=(40, 120, 260, 420)):
    ac = charger("cnn")
    fig, axes = plt.subplots(2, len(pas), figsize=(3.4 * len(pas), 7))
    for j, t in enumerate(pas):
        env, obs = monde_exemple(pas=t)
        s, a = saillance(ac, obs)
        axes[0, j].imshow(image_rgb(env.image[0]), interpolation="nearest")
        axes[0, j].set_title(f"t = {t} : action « {C.NOMS_ACTIONS[a]} »", fontsize=10)
        axes[1, j].imshow(s.sum(axis=0), cmap="inferno", interpolation="nearest")
        axes[1, j].set_title("pixels qui influencent la décision", fontsize=9)
        for a_ in axes[:, j]:
            a_.plot(V.TAILLE_IMAGE / 2 - .5, V.TAILLE_IMAGE / 2 - .5, marker="^", color="#e0b000", ms=7)
            a_.set_xticks([]); a_.set_yticks([])
    fig.suptitle("Carte de saillance du CNN : |gradient de log π(action choisie) par rapport à chaque pixel|", fontsize=11)
    fig.tight_layout(); fig.savefig(sortie, dpi=120); plt.close(fig)


def preferences_image(ac, canal, distance=80.0, n_angles=24):
    """Un seul objet (graine ou prédateur) placé à `distance` dans la direction θ, rien d'autre en vue.
    -> angles (n,), probabilités des 6 actions (n, 6)"""
    from vision import intensite
    angles = np.linspace(-np.pi, np.pi, n_angles, endpoint=False)
    rayon = C.RAYON_GRAINE if canal == 0 else C.PREDATEUR["rayon"]
    X = np.zeros((n_angles, V.N_ENTREES_VISION), dtype=np.float32)
    X[:, -1] = 0.5
    for i, th in enumerate(angles):                       # θ = 0 devant, θ > 0 à droite
        centre = distance * np.array([np.cos(th), np.sin(th)])            # (devant, droite)
        img = intensite(np.linalg.norm(GRILLE - centre, axis=-1) - rayon)
        X[i, canal * V.TAILLE_IMAGE ** 2:(canal + 1) * V.TAILLE_IMAGE ** 2] = img.ravel()
    with torch.no_grad():
        p = ac.distribution(torch.as_tensor(X)).probs.numpy()
    return angles, p


def correlation_reflexe(ac, canal, champ=C.PROIE["champ_vision"]):
    """Corrélation entre la direction de l'objet et la rotation choisie, dans le champ de 240° de l'étape 3
    (comparable aux « réflexes » de l'étape 3 : +1 = se tourne vers l'objet, −1 = s'en détourne)."""
    angles, p = preferences_image(ac, canal, n_angles=36)
    garde = np.abs(angles) <= champ / 2
    rotation = (p @ np.array([a[0] for a in C.ACTIONS]))[garde]           # rotation moyenne sous π
    return float(np.corrcoef(angles[garde], rotation)[0, 1])


def fig_reflexes(sortie):
    reseaux = {LIBELLES[r]: charger(r) for r in LIBELLES if os.path.exists(os.path.join(V.RESULTATS, f"ppo_{r}.pt"))}
    fig, axes = plt.subplots(len(reseaux), 2, figsize=(11, 3.4 * len(reseaux)), squeeze=False)
    for ligne, (nom, ac) in zip(axes, reseaux.items()):
        for ax, (canal, objet) in zip(ligne, ((0, "une graine"), (2, "un prédateur"))):
            angles, p = preferences_image(ac, canal)
            im = ax.imshow(np.log(p.T + 1e-9) - np.log(p.T + 1e-9).mean(axis=0), cmap="RdBu_r", aspect="auto")
            ax.scatter(np.arange(len(angles)), p.argmax(axis=1), marker="*", color="k", s=50)
            ax.set_yticks(range(C.N_ACTIONS)); ax.set_yticklabels(C.NOMS_ACTIONS)
            ax.set_xticks(range(0, len(angles), 3))
            ax.set_xticklabels([f"{np.degrees(a):+.0f}°" for a in angles[::3]], fontsize=8)
            r = correlation_reflexe(ac, canal)
            ax.set_title(f"{nom} : {objet} à 80 unités (corrélation {r:+.2f})", fontsize=10)
            ax.set_xlabel("direction de l'objet (0° = devant, négatif = à gauche, ±180° = derrière)")
            fig.colorbar(im, ax=ax, fraction=.04)
    fig.suptitle("Réflexes appris à partir des pixels : log π(a|s), écart à la moyenne des 6 actions (★ = action choisie)")
    fig.tight_layout(); fig.savefig(sortie, dpi=120); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default=os.path.join(V.ICI, "..", "..", "docs", "assets"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(args.assets, exist_ok=True)

    def A(nom):
        return os.path.join(args.assets, nom)
    fig_vue(A("eco4_vue.png"))
    fig_apprentissage(A("eco4_apprentissage.png"))
    if os.path.exists(os.path.join(V.RESULTATS, "evaluation.csv")):
        fig_comparaison(A("eco4_comparaison.png"))
    if os.path.exists(os.path.join(V.RESULTATS, "ppo_cnn.pt")):
        fig_filtres(A("eco4_filtres.png"))
        fig_saillance(A("eco4_saillance.png"))
        fig_reflexes(A("eco4_reflexes.png"))
        for r in LIBELLES:
            if os.path.exists(os.path.join(V.RESULTATS, f"ppo_{r}.pt")):
                ac = charger(r)
                print(f"réflexes {r} : graine {correlation_reflexe(ac, 0):+.2f}, prédateur {correlation_reflexe(ac, 2):+.2f}")
    print("figures écrites dans", os.path.abspath(args.assets))

"""
Figures de documentation de l'étape 3 (préfixe eco3_), à partir des fichiers de resultats/.

    python figures.py --assets ../../docs/assets

    eco3_apprentissage.png   graines mangées par épisode pendant l'entraînement (DQN, PPO s'il existe)
    eco3_dqn_perte.png       perte de Huber et valeur Q moyenne pendant l'entraînement de DQN
    eco3_ppo_mesures.png     perte du critique, entropie de la politique et fraction de ratios « clippés » (PPO)
    eco3_comparaison.png     hasard / neuroévolution / DQN / PPO sur les mêmes 50 épisodes de test
    eco3_trajectoires.png    trajectoires de la proie sur trois épisodes de test
    eco3_reflexes.png        action préférée quand une graine ou un prédateur est vu sur chaque rayon
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import config as C
from evaluation import evaluer

ICI = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ICI, "resultats")
COULEURS = {"hasard": "#9aa0a6", "neuroévolution": "#3a9d5d", "DQN": "#2f6fd0", "PPO": "#c0502f", "PPO (tirage)": "#e08a5c"}


def lire(chemin):
    with open(chemin, encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    return {k: np.array([float(l[k]) if k != "cause" and k != "methode" else l[k] for l in lignes])
            for k in lignes[0]}


def moyenne_glissante(x, n=200):
    if len(x) < n:
        n = max(1, len(x) // 5)
    return np.convolve(x, np.ones(n) / n, mode="valid")


def references():
    """Moyennes des politiques de référence dans evaluation.csv (graines par épisode de test)."""
    chemin = os.path.join(RES, "evaluation.csv")
    if not os.path.exists(chemin):
        return {}
    E = lire(chemin)
    return {m: E["graines"][E["methode"] == m].mean() for m in np.unique(E["methode"])}


def fig_apprentissage(sortie):
    refs = references()
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for nom in ("DQN", "PPO"):
        chemin = os.path.join(RES, f"{nom.lower()}_episodes.csv")
        if not os.path.exists(chemin):
            continue
        E = lire(chemin)
        g = moyenne_glissante(E["graines"])
        ax.plot(E["pas"][len(E["pas"]) - len(g):] / 1e6, g, color=COULEURS[nom], lw=1.8, label=f"{nom} (entraînement)")
    for nom in ("hasard", "neuroévolution"):
        if nom in refs:
            ax.axhline(refs[nom], color=COULEURS[nom], ls="--", lw=1.2, label=f"{nom} (test) : {refs[nom]:.1f}")
    ax.set_xlabel("pas de temps d'entraînement (millions, cumulés sur les mondes parallèles)")
    ax.set_ylabel("graines mangées par épisode")
    ax.set_title("Courbe d'apprentissage (moyenne glissante sur 200 épisodes)")
    ax.grid(alpha=.3); ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(sortie, dpi=120); plt.close(fig)


def fig_dqn_perte(sortie):
    M = lire(os.path.join(RES, "dqn_pertes.csv"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    a1.plot(M["pas"] / 1e6, M["perte"], color="#bbb", lw=.6)
    a1.plot(M["pas"][49:] / 1e6, moyenne_glissante(M["perte"], 50), color=COULEURS["DQN"], lw=1.6)
    a1.set_title("Perte de Huber (Q(s,a) − cible)"); a1.set_xlabel("pas (millions)"); a1.set_yscale("log")
    a2.plot(M["pas"] / 1e6, M["q_moyen"], color=COULEURS["DQN"], lw=1.4)
    a2.set_title("Valeur Q moyenne des actions jouées"); a2.set_xlabel("pas (millions)")
    for a in (a1, a2):
        a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(sortie, dpi=120); plt.close(fig)


def fig_ppo_mesures(sortie):
    M = lire(os.path.join(RES, "ppo_pertes.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, (cle, titre) in zip(axes, (("critique", "Perte du critique (V(s) − retour)²"),
                                       ("entropie", "Entropie de la politique (max ln 6 = 1,79)"),
                                       ("fraction_clip", "Fraction des ratios hors de [0,8 ; 1,2]"))):
        ax.plot(M["pas"] / 1e6, M[cle], color="#ddb", lw=.6)
        ax.plot(M["pas"][19:] / 1e6, moyenne_glissante(M[cle], 20), color=COULEURS["PPO"], lw=1.6)
        ax.set_title(titre, fontsize=10); ax.set_xlabel("pas (millions)"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(sortie, dpi=120); plt.close(fig)


def fig_comparaison(sortie):
    E = lire(os.path.join(RES, "evaluation.csv"))
    methodes = [m for m in COULEURS if m in set(E["methode"])]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, m in enumerate(methodes):
        g = E["graines"][E["methode"] == m]
        err = g.std() / np.sqrt(len(g))
        a1.bar(i, g.mean(), color=COULEURS[m], yerr=err, capsize=4)
        a1.text(i, g.mean() + err + 0.3, f"{g.mean():.1f}", ha="center")
        causes = E["cause"][E["methode"] == m]
        bas = 0
        for cause, col in (("temps", "#3a9d5d"), ("prédation", "#d0402f"), ("faim", "#d9a400")):
            f = np.mean(causes == cause)
            a2.bar(i, f, bottom=bas, color=col, label=cause if i == 0 else None)
            if f > 0.06:
                a2.text(i, bas + f / 2, f"{f:.0%}", ha="center", va="center", color="white", fontsize=9)
            bas += f
    for a in (a1, a2):
        a.set_xticks(range(len(methodes))); a.set_xticklabels(methodes)
    a1.set_title(f"Graines mangées par épisode ({len(g)} épisodes de test identiques)")
    a2.set_title("Comment finit l'épisode"); a2.legend(["survit 1 000 pas", "mangée", "morte de faim"],
                                                       loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(sortie, dpi=120); plt.close(fig)


def fig_trajectoires(politiques, sortie, episodes=(0, 1, 2)):
    fig, axes = plt.subplots(len(politiques), len(episodes), figsize=(4.2 * len(episodes), 4.2 * len(politiques)),
                             squeeze=False)
    for ligne, (nom, pol) in zip(axes, politiques.items()):
        res = evaluer(pol, n_episodes=max(episodes) + 1, trajectoires=True)
        for ax, k in zip(ligne, episodes):
            r = res[k]
            for (cx, cy, cr) in C.ROCHERS:
                ax.add_patch(plt.Circle((cx, cy), cr, color="#8a8f98"))
            ax.scatter(*r["graines_debut"].T, s=6, color="#3a9d5d")
            ax.plot(*r["chemin"].T, color=COULEURS[nom], lw=1)
            ax.scatter(*r["chemin"][0], color=COULEURS[nom], s=40, marker="o", zorder=3)
            for p in range(r["chemin_pred"].shape[1]):
                ax.plot(*r["chemin_pred"][:, p].T, color="#d0402f", lw=.7, alpha=.7)
            ax.set_xlim(0, C.LARGEUR); ax.set_ylim(C.HAUTEUR, 0); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{nom} — épisode {k} : {r['graines']} graines, {r['cause']} à t={r['duree']}", fontsize=9)
    fig.tight_layout(); fig.savefig(sortie, dpi=110); plt.close(fig)


def preferences(scores_fn, canal, proximite=0.6):
    """Situation artificielle (même idée que les « réflexes » des étapes 1 et 2) : un seul objet vu
    sur un seul rayon. -> scores (R, 6) pour chaque rayon k (de gauche à droite)."""
    R = C.PROIE["nb_rayons"]
    X = np.zeros((R, C.N_ENTREES), dtype=np.float32)
    X[:, -1] = 0.5
    for k in range(R):
        X[k, canal * R + k] = proximite
    return scores_fn(torch.from_numpy(X))


def fig_reflexes(scores, sortie, titre):
    """scores : dict nom -> fonction (obs tenseur) -> scores (R, 6) en numpy (Q ou probabilités)."""
    fig, axes = plt.subplots(len(scores), 2, figsize=(11, 3.6 * len(scores)), squeeze=False)
    angles = np.degrees(np.linspace(-C.PROIE["champ_vision"] / 2, C.PROIE["champ_vision"] / 2, C.PROIE["nb_rayons"]))
    for ligne, (nom, f) in zip(axes, scores.items()):
        for ax, (canal, objet) in zip(ligne, ((0, "une graine"), (2, "un prédateur"))):
            S = preferences(f, canal)
            S = S - S.mean(axis=1, keepdims=True)          # on compare les actions entre elles
            im = ax.imshow(S.T, cmap="RdBu_r", aspect="auto", vmin=-np.abs(S).max(), vmax=np.abs(S).max())
            ax.scatter(np.arange(len(S)), S.argmax(axis=1), marker="*", color="k", s=60)
            ax.set_yticks(range(C.N_ACTIONS)); ax.set_yticklabels(C.NOMS_ACTIONS)
            ax.set_xticks(range(len(S))); ax.set_xticklabels([f"{a:+.0f}°" for a in angles], fontsize=8)
            ax.set_xlabel("rayon où l'objet est vu (négatif = à gauche)")
            ax.set_title(f"{nom} : {objet} en vue (★ = action choisie)")
            fig.colorbar(im, ax=ax, fraction=.04)
    fig.suptitle(titre); fig.tight_layout(); fig.savefig(sortie, dpi=120); plt.close(fig)


def charger_agents():
    """-> dict nom -> (réseau, politique, fonction de scores) pour les agents entraînés présents."""
    from dqn import politique_dqn
    from reseaux import ActeurCritique, ReseauQ
    agents = {}
    if os.path.exists(os.path.join(RES, "dqn.pt")):
        q = ReseauQ(); q.load_state_dict(torch.load(os.path.join(RES, "dqn.pt"))); q.eval()
        agents["DQN"] = (q, politique_dqn(q), lambda x, q=q: q(x).detach().numpy())
    if os.path.exists(os.path.join(RES, "ppo.pt")):
        from ppo import politique_ppo
        ac = ActeurCritique(); ac.load_state_dict(torch.load(os.path.join(RES, "ppo.pt"))); ac.eval()
        agents["PPO"] = (ac, politique_ppo(ac), lambda x, ac=ac: torch.log_softmax(ac.acteur(x), -1).detach().numpy())
    return agents


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default=os.path.join(ICI, "..", "..", "docs", "assets"))
    args = ap.parse_args()
    os.makedirs(args.assets, exist_ok=True)

    def A(nom):
        return os.path.join(args.assets, nom)
    agents = charger_agents()
    fig_apprentissage(A("eco3_apprentissage.png"))
    if os.path.exists(os.path.join(RES, "dqn_pertes.csv")):
        fig_dqn_perte(A("eco3_dqn_perte.png"))
    if os.path.exists(os.path.join(RES, "ppo_pertes.csv")):
        fig_ppo_mesures(A("eco3_ppo_mesures.png"))
    fig_comparaison(A("eco3_comparaison.png"))
    fig_trajectoires({nom: a[1] for nom, a in agents.items()}, A("eco3_trajectoires.png"))
    fig_reflexes({nom: a[2] for nom, a in agents.items()}, A("eco3_reflexes.png"),
                 "Réflexes appris (DQN : Q(s,a) ; PPO : log π(a|s)) — écart à la moyenne des 6 actions")
    print("figures écrites dans", os.path.abspath(args.assets))

"""
Figures de documentation de l'étape 5 (préfixe eco5_), à partir des fichiers de resultats/.

    python figures_memoire.py --assets ../../docs/assets

    eco5_monde.png          le monde : l'oasis qui déménage à chaque saison, le jour et la nuit vus par la proie
    eco5_apprentissage.png  graines par épisode pendant l'entraînement, pour les 5 agents
    eco5_comparaison.png    les méthodes sur les mêmes 200 épisodes de test : total, jour / nuit, temps passé dans l'oasis la nuit
    eco5_cycle.png          au fil des 100 pas d'un cycle jour-nuit : graines mangées et présence dans l'oasis
    eco5_trajectoires.png   un épisode de test joué par le GRU et par le MLP sans mémoire (trace colorée jour / nuit)
    eco5_sonde.png          « lire dans la mémoire » : retrouver la direction de l'oasis à partir de h, pendant la nuit
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import config_memoire as M  # noqa: E402
from evaluation_memoire import (LIBELLES, charger, evaluer, existe, fabrique_recurrente,  # noqa: E402
                                fabrique_sans_memoire)
from ppo_memoire import AGENTS  # noqa: E402
from saisons import MondesSaisons, est_nuit  # noqa: E402

C = M.C
COULEURS = {"hasard": "#9aa0a6", "PPO étape 3 (tel quel)": "#c0502f", "PPO étape 3 (sans nuit)": "#e8a08a",
            "PPO sans mémoire (MLP)": "#2f9fb0", "PPO fenêtre 4 pas": "#7fb3d5",
            "PPO mémoire (GRU)": "#6a3fb5", "PPO mémoire (GRU) amnésique": "#b9a5e0",
            "PPO mémoire (LSTM)": "#3a9d5d", "PPO mémoire (LSTM) amnésique": "#a8d5b5", "PPO oracle": "#d9a400"}
COURTS = {"hasard": "hasard", "PPO étape 3 (tel quel)": "étape 3\ntelle quelle",
          "PPO étape 3 (sans nuit)": "étape 3\nsans nuit", "PPO sans mémoire (MLP)": "MLP\nsans mémoire",
          "PPO fenêtre 4 pas": "MLP\nfenêtre 4 pas", "PPO mémoire (GRU)": "GRU", "PPO mémoire (GRU) amnésique": "GRU\namnésique",
          "PPO mémoire (LSTM)": "LSTM", "PPO mémoire (LSTM) amnésique": "LSTM\namnésique", "PPO oracle": "oracle\n(voit la nuit)"}
JOUR, NUIT = "#e0a020", "#2b3a67"


def lire(chemin):
    with open(chemin, encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))

    def val(k, v):
        if k in ("cause", "methode"):
            return v
        return float(v) if v != "" else np.nan
    return {k: np.array([val(k, l[k]) for l in lignes]) for k in lignes[0]}


def moyenne_glissante(x, n=200):
    n = min(n, max(1, len(x) // 5))
    return np.convolve(x, np.ones(n) / n, mode="valid")


def dessiner_arene(ax, oasis=None, ancienne=None):
    for (cx, cy, cr) in C.ROCHERS:
        ax.add_patch(plt.Circle((cx, cy), cr, color="#8a8f98"))
    if ancienne is not None:
        ax.add_patch(plt.Circle(tuple(ancienne), M.RAYON_OASIS, fill=False, ec="#3a9d5d", ls="--", lw=1))
    if oasis is not None:
        ax.add_patch(plt.Circle(tuple(oasis), M.RAYON_OASIS, color="#3a9d5d", alpha=0.15, ec="#3a9d5d", lw=1.2))
    ax.set_xlim(0, C.LARGEUR); ax.set_ylim(C.HAUTEUR, 0)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])


def dessiner_rayons(ax, env, b=0):
    """Les 9 rayons de la proie, colorés selon ce qu'ils touchent (comme dans le visualiseur de l'étape 3)."""
    couleurs = {0: "#c8c8c8", 1: "#3a9d5d", 2: "#6b6f78", 3: "#d0402f"}
    for k, off in enumerate(env.offsets):
        a = env.angle[b] + off
        d = min(env.dist_rayons[b, k], C.PROIE["portee"])
        fin = env.pos[b] + d * np.array([np.cos(a), np.sin(a)])
        ax.plot(*np.array([env.pos[b], fin]).T, color=couleurs[int(env.type_rayons[b, k])], lw=1)


def enregistreur(fabrique, journal):
    """Enveloppe une fabrique de politique pour noter, avant chaque pas : t, graines mangées, position, oasis."""
    def f(n):
        agir = fabrique(n)

        def g(obs, env):
            journal.append(dict(t=env.t.copy(), graines=env.graines_mangees.copy(), pos=env.pos.copy(),
                                oasis=env.oasis.copy()))
            return agir(obs, env)
        return g
    return f


def politique(agent, amnesie=False):
    ac = charger(agent)
    return (fabrique_recurrente(ac, amnesie=amnesie) if AGENTS[agent][2] else fabrique_sans_memoire(ac)), AGENTS[agent][0]


# ---------------------------------------------------------------- figures
def fig_monde(sortie):
    env = MondesSaisons(1, rng=np.random.default_rng(C.EVAL_GRAINE), predateurs=True)
    env.reinitialiser()
    # on place la proie au bord de l'oasis, tournée vers son centre, pour que ses rayons voient des graines
    v = env.oasis[0] - env.pos[0]
    env.pos[0] = env.oasis[0] - 150 * v / np.linalg.norm(v)
    env.angle[0] = np.arctan2(v[1], v[0])
    fig = plt.figure(figsize=(14, 5.6))
    for i, (titre, t) in enumerate([("le jour (t = 30) : la proie voit les graines", 30),
                                     ("la nuit (t = 70) : les graines sont invisibles", 70)]):
        ax = fig.add_axes([0.01 + i * 0.25, 0.24, 0.24, 0.68])
        env.t[:] = t
        env.observer()
        dessiner_arene(ax, env.oasis[0])
        if t < 60:
            ax.scatter(*env.graines[0].T, s=12, color="#3a9d5d")
        else:
            ax.scatter(*env.graines[0].T, s=12, color="#3a9d5d", alpha=0.25)
            ax.set_facecolor("#e6e9f2")
        dessiner_rayons(ax, env)
        ax.add_patch(plt.Circle(tuple(env.pos[0]), C.PROIE["rayon"], color="#e0b000", zorder=3))
        for p in range(env.P):
            ax.add_patch(plt.Circle(tuple(env.pos_pred[0, p]), C.PREDATEUR["rayon"], color="#d0402f"))
        ax.set_title(titre, fontsize=10)
    ax = fig.add_axes([0.51, 0.24, 0.24, 0.68])
    ancienne = env.oasis[0].copy()
    env.t[:] = M.DUREE_SAISON
    env.changer_saison(np.array([0]))
    dessiner_arene(ax, env.oasis[0], ancienne)
    ax.scatter(*env.graines[0].T, s=12, color="#3a9d5d")
    ax.add_patch(plt.Circle(tuple(env.pos[0]), C.PROIE["rayon"], color="#e0b000", zorder=3))
    ax.annotate("", env.oasis[0], ancienne, arrowprops=dict(arrowstyle="->", color="#3a9d5d", lw=1.5, ls="--"))
    ax.set_title("changement de saison (t = 250) :\nles graines fanent, l'oasis fleurit ailleurs", fontsize=10)
    ax = fig.add_axes([0.78, 0.24, 0.21, 0.68]); ax.axis("off")
    ax.text(0, 0.98, "Ce que la proie ne voit pas :", weight="bold", va="top")
    ax.text(0, 0.88, "• où est l'oasis (tirée au hasard\n  à chaque saison)\n• les graines, la nuit\n\n"
            "Ce qu'elle voit :\n• ses 28 capteurs de l'étape 3\n  (canal « graine » éteint la nuit)\n"
            "• la lumière : 1 le jour, 0 la nuit", va="top", fontsize=10)
    frise = fig.add_axes([0.04, 0.11, 0.92, 0.06])
    for t0 in range(0, C.DUREE_EPISODE, M.CYCLE_JOUR):
        frise.barh(0, M.CYCLE_JOUR - M.DUREE_NUIT, left=t0, color=JOUR, alpha=0.8)
        frise.barh(0, M.DUREE_NUIT, left=t0 + M.CYCLE_JOUR - M.DUREE_NUIT, color=NUIT, alpha=0.9)
    for k in range(1, M.NB_SAISONS):
        frise.axvline(k * M.DUREE_SAISON, color="#3a9d5d", lw=3)
    for k in range(M.NB_SAISONS):
        frise.text((k + 0.5) * M.DUREE_SAISON, 0.55, f"saison {k + 1}", ha="center", va="bottom", fontsize=9)
    frise.set_xlim(0, C.DUREE_EPISODE); frise.set_ylim(-0.5, 1.2); frise.set_yticks([])
    frise.set_xlabel("pas de temps dans l'épisode (jaune : jour, bleu : nuit, vert : changement de saison)")
    for sp in ("top", "right", "left"):
        frise.spines[sp].set_visible(False)
    fig.savefig(sortie, dpi=120); plt.close(fig)


def fig_apprentissage(sortie):
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for agent in ("mlp", "fenetre", "gru", "lstm", "oracle"):
        chemin = os.path.join(M.RESULTATS, f"ppo_{agent}_episodes.csv")
        if os.path.exists(chemin):
            E = lire(chemin)
            g = moyenne_glissante(E["graines"])
            ax.plot(E["pas"][len(E["pas"]) - len(g):] / 1e6, g, color=COULEURS[LIBELLES[agent]], lw=1.8,
                    label=LIBELLES[agent])
    ax.set_xlabel("pas de temps d'entraînement (millions, cumulés sur les 16 mondes)")
    ax.set_ylabel("graines mangées par épisode")
    ax.set_title("Courbes d'apprentissage dans le monde à saisons (moyenne glissante sur 200 épisodes)")
    ax.grid(alpha=.3); ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(sortie, dpi=120); plt.close(fig)


def fig_comparaison(sortie):
    E = lire(os.path.join(M.RESULTATS, "evaluation.csv"))
    methodes = [m for m in COULEURS if m in set(E["methode"])]
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(18, 5), gridspec_kw=dict(width_ratios=[1.3, 1.3, 1]))
    x = np.arange(len(methodes))
    for i, m in enumerate(methodes):
        sel = E["methode"] == m
        g = E["graines"][sel]
        err = g.std() / np.sqrt(len(g))
        a1.bar(i, g.mean(), color=COULEURS[m], yerr=err, capsize=4)
        a1.text(i, g.mean() + err + 0.3, f"{g.mean():.1f}", ha="center", fontsize=9)
        j, n = E["graines_jour"][sel].mean(), E["graines_nuit"][sel].mean()
        a2.bar(i - 0.2, j, 0.4, color=JOUR, label="le jour (60 % du temps)" if i == 0 else None)
        a2.bar(i + 0.2, n, 0.4, color=NUIT, label="la nuit (40 % du temps)" if i == 0 else None)
        a2.text(i + 0.2, n + 0.2, f"{n:.1f}", ha="center", fontsize=8, color=NUIT)
        a3.barh(i, np.nanmean(E["oasis_nuit"][sel]), color=COULEURS[m])
        a3.text(np.nanmean(E["oasis_nuit"][sel]) + 0.01, i, f"{np.nanmean(E['oasis_nuit'][sel]):.0%}", va="center", fontsize=9)
    for ax in (a1, a2):
        ax.set_xticks(x, [COURTS[m] for m in methodes], fontsize=8, rotation=35, ha="right", rotation_mode="anchor")
        ax.grid(axis="y", alpha=.3)
    a1.set_ylabel("graines par épisode (moyenne ± erreur type)")
    a1.set_title("200 épisodes de test identiques")
    a2.set_ylabel("graines par épisode"); a2.legend(); a2.set_title("Le jour et la nuit")
    a3.set_yticks(x, [COURTS[m].replace("\n", " ") for m in methodes], fontsize=8); a3.invert_yaxis()
    a3.set_xlabel("part des pas de nuit passés dans l'oasis"); a3.set_xlim(0, 1)
    a3.set_title("La nuit, reste-t-elle dans l'oasis\nqu'elle ne voit plus ?"); a3.grid(axis="x", alpha=.3)
    fig.tight_layout(); fig.savefig(sortie, dpi=120); plt.close(fig)


def fig_cycle(sortie, agents=("mlp", "fenetre", "gru", "lstm", "oracle")):
    """Pour chaque pas du cycle de 100 (60 de jour, 40 de nuit) : graines mangées par pas et présence dans l'oasis,
    moyennées sur les 200 épisodes de test et les 10 cycles de chaque épisode."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.6))
    variantes = [(a, False) for a in agents if existe(a)]
    if existe("lstm"):
        variantes.append(("lstm", True))
    for agent, amnesie in variantes:
        journal = []
        fab, mondes = politique(agent, amnesie)
        evaluer(enregistreur(fab, journal), mondes)
        t = np.array([j["t"] for j in journal]); g = np.array([j["graines"] for j in journal])
        dans = np.array([np.linalg.norm(j["pos"] - j["oasis"], axis=1) < M.RAYON_OASIS for j in journal])
        vivant = ~(np.cumsum((t == 0) & (np.arange(len(t))[:, None] > 0), axis=0) > 0)
        mange = np.zeros_like(g, dtype=float); mange[:-1] = np.diff(g, axis=0)
        valide = vivant[:-1] & vivant[1:]
        phase = t[:-1] % M.CYCLE_JOUR
        nom = LIBELLES[agent] + (" amnésique" if amnesie else "")
        style = dict(color=COULEURS[nom], lw=2 if not amnesie else 1.4, ls="--" if amnesie else "-", label=nom)
        a1.plot(range(M.CYCLE_JOUR), moyenne_glissante_phase(mange[:-1], phase, valide), **style)
        a2.plot(range(M.CYCLE_JOUR), [dans[:-1][valide & (phase == k)].mean() for k in range(M.CYCLE_JOUR)], **style)
    for ax in (a1, a2):
        ax.axvspan(M.CYCLE_JOUR - M.DUREE_NUIT, M.CYCLE_JOUR, color=NUIT, alpha=0.12)
        ax.set_xlabel("pas dans le cycle (fond bleu : nuit)"); ax.grid(alpha=.3); ax.set_xlim(0, M.CYCLE_JOUR - 1)
    a1.set_ylabel("graines mangées par pas (moyenne glissante sur 5 pas)")
    a1.set_title("Manger au fil du cycle jour-nuit")
    a2.set_ylabel("part des proies dans l'oasis"); a2.set_title("Rester dans l'oasis au fil du cycle")
    a1.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(sortie, dpi=120); plt.close(fig)


def moyenne_glissante_phase(mange, phase, valide, n=5):
    """Graines par pas pour chaque phase du cycle, lissées sur n phases (circulairement)."""
    m = np.array([mange[valide & (phase == k)].mean() for k in range(M.CYCLE_JOUR)])
    m2 = np.r_[m[-(n // 2):], m, m[:n // 2]]
    return np.convolve(m2, np.ones(n) / n, mode="valid")


def fig_trajectoires(sortie, episode=None, saison=1):
    """Même épisode de test joué par le LSTM et par le MLP ; on montre une saison, trace colorée jour / nuit."""
    agents = [a for a in ("lstm", "mlp") if existe(a)]
    res = {}
    for a in agents:
        fab, mondes = politique(a)
        res[a] = evaluer(fab, mondes, trajectoires=True)
    debut, fin = saison * M.DUREE_SAISON, (saison + 1) * M.DUREE_SAISON
    if episode is None:          # un épisode où les deux vivent toute la saison, avec le plus grand écart de graines sur la saison
        ok = [b for b in range(len(res[agents[0]])) if all(res[a][b]["duree"] > fin for a in agents)]

        def ecart(b):
            r1, r2 = res[agents[0]][b], res[agents[-1]][b]
            return r1[f"graines_s{saison + 1}"] - r2[f"graines_s{saison + 1}"]
        episode = max(ok or [0], key=ecart)
    fig, axes = plt.subplots(1, len(agents), figsize=(6.2 * len(agents), 6.6))
    for ax, a in zip(np.atleast_1d(axes), agents):
        r = res[a][episode]
        ch, oa = r["chemin"], r["oasis"]
        dessiner_arene(ax, oa[min(debut + 1, len(oa) - 1)], oa[debut - 1] if debut > 0 else None)
        for t in range(debut, min(fin, len(ch) - 1)):
            ax.plot(*ch[t:t + 2].T, color=NUIT if est_nuit(t) else JOUR, lw=1.8)
        ax.plot(*ch[debut], "o", color="#e0b000", ms=9, mec="k")
        nuit = r["oasis_nuit"]
        ax.set_title(f"{LIBELLES[a]}\nsaison {saison + 1} (pas {debut} à {fin}) : {r[f'graines_s{saison + 1}']} graines, "
                     f"{nuit:.0%} des nuits de l'épisode dans l'oasis", fontsize=10)
    axes = np.atleast_1d(axes)
    axes[0].plot([], [], color=JOUR, lw=2, label="jour"); axes[0].plot([], [], color=NUIT, lw=2, label="nuit")
    axes[0].plot([], [], "o", color="#e0b000", mec="k", label="début de la saison")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle(f"Épisode de test n° {episode} (vert : oasis de la saison ; pointillés : celle de la saison d'avant)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(sortie, dpi=120); plt.close(fig)


def activations_mlp(ac, obs):
    """Dernière couche cachée de l'acteur d'un MLP sans mémoire (64 neurones) : la sonde « témoin »."""
    with torch.no_grad():
        return ac.acteur[:-1](torch.as_tensor(obs, dtype=torch.float32)).numpy()


def sonde_lineaire(X, Y, appr, test, alpha=1.0):
    """Régression ridge X -> Y apprise sur les lignes appr, R² mesuré sur les lignes test (par coordonnée, moyen)."""
    Xa = np.c_[X[appr], np.ones(appr.sum())]
    W = np.linalg.solve(Xa.T @ Xa + alpha * np.eye(Xa.shape[1]), Xa.T @ Y[appr])
    P = np.c_[X[test], np.ones(test.sum())] @ W
    r2 = 1 - ((P - Y[test]) ** 2).sum(0) / ((Y[test] - Y[test].mean(0)) ** 2).sum(0)
    return float(r2.mean())


def donnees_sonde(agent, n_episodes=100, graine=2000):
    """Joue n_episodes et range, à chaque pas : mémoire h (ou couche cachée du MLP), temps,
    et ce qu'il faudrait savoir la nuit : direction de l'oasis dans le repère de la proie (cos, sin) et distance."""
    ac = charger(agent)
    lignes = []
    if AGENTS[agent][2]:
        evaluer(fabrique_recurrente(ac, memoire=lignes), n_episodes=n_episodes, graine=graine)
    else:
        def fabrique(n):
            agir = fabrique_sans_memoire(ac)(n)

            def f(obs, env):
                lignes.append(dict(h=activations_mlp(ac, obs), t=env.t.copy(), pos=env.pos.copy(),
                                   angle=env.angle.copy(), oasis=env.oasis.copy()))
                return agir(obs, env)
            return f
        evaluer(fabrique, AGENTS[agent][0], n_episodes=n_episodes, graine=graine)
    H = np.array([l["h"] for l in lignes])                       # (pas, mondes, 64)
    t = np.array([l["t"] for l in lignes])                       # (pas, mondes)
    d = np.array([l["oasis"] - l["pos"] for l in lignes])        # vecteur proie -> centre de l'oasis
    a = np.array([l["angle"] for l in lignes])
    devant = d[..., 0] * np.cos(a) + d[..., 1] * np.sin(a)
    droite = -d[..., 0] * np.sin(a) + d[..., 1] * np.cos(a)
    angle = np.arctan2(droite, devant)                           # angle de l'oasis par rapport au cap de la proie
    direction = np.stack([np.cos(angle), np.sin(angle)], axis=-1)   # (cos, sin) : « devant / derrière », « droite / gauche »
    distance = np.hypot(devant, droite)[..., None] / C.LARGEUR
    cible = np.concatenate([direction, distance], axis=-1)
    ep = np.broadcast_to(np.arange(t.shape[1]), t.shape)
    # un monde dont l'épisode est fini repart à t = 0 : on écarte ces pas-là
    vivant = ~(np.cumsum((t == 0) & (np.arange(len(t))[:, None] > 0), axis=0) > 0)
    return H[vivant], t[vivant], ep[vivant], cible[vivant]


def fig_sonde(sortie):
    """Peut-on lire dans les 64 neurones où est l'oasis (que la proie ne voit jamais) ?
    Sonde linéaire apprise sur la moitié des épisodes, R² mesuré sur l'autre moitié, pour chaque pas du cycle jour-nuit :
    à gauche la distance de l'oasis, à droite sa direction par rapport au cap."""
    agents = [a for a in ("lstm", "gru", "mlp") if existe(a)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    resultats = {}
    nuit = est_nuit(np.arange(M.CYCLE_JOUR))
    for a in agents:
        H, t, ep, Y = donnees_sonde(a)
        appr, test = ep % 2 == 0, ep % 2 == 1                  # moitié des épisodes pour apprendre, l'autre pour tester
        phase = t % M.CYCLE_JOUR
        resultats[a] = {}
        for ax, (nom, cols) in zip(axes, (("distance", [2]), ("direction", [0, 1]))):
            r2 = np.array([sonde_lineaire(H, Y[:, cols], appr & (phase == k), test & (phase == k))
                           for k in range(M.CYCLE_JOUR)])
            resultats[a][nom] = dict(jour=round(float(r2[~nuit].mean()), 2), nuit=round(float(r2[nuit].mean()), 2))
            ax.plot(range(M.CYCLE_JOUR), r2, lw=2, color=COULEURS[LIBELLES[a]],
                    label=f"{LIBELLES[a]} ({'état caché h' if AGENTS[a][2] else 'couche cachée'})")
    for ax, titre in zip(axes, ("distance de l'oasis", "direction de l'oasis (cos, sin de l'angle avec le cap)")):
        ax.axvspan(M.CYCLE_JOUR - M.DUREE_NUIT, M.CYCLE_JOUR, color=NUIT, alpha=0.12)
        ax.axhline(0, color="k", lw=0.8); ax.grid(alpha=.3)
        ax.set_xlabel("pas dans le cycle (fond bleu : nuit)"); ax.set_xlim(0, M.CYCLE_JOUR - 1)
        ax.set_title(f"Retrouver la {titre}\nà partir des 64 neurones (régression linéaire)", fontsize=10)
    axes[0].set_ylabel("R² de la sonde (épisodes de test)"); axes[0].legend(fontsize=9)
    fig.tight_layout(); fig.savefig(sortie, dpi=120); plt.close(fig)
    return resultats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default=os.path.join(M.ICI, "..", "..", "docs", "assets"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(args.assets, exist_ok=True)
    for nom, f in [("eco5_monde", fig_monde), ("eco5_apprentissage", fig_apprentissage),
                   ("eco5_comparaison", fig_comparaison), ("eco5_cycle", fig_cycle),
                   ("eco5_trajectoires", fig_trajectoires), ("eco5_sonde", fig_sonde)]:
        r = f(os.path.join(args.assets, nom + ".png"))
        print(nom, r if r is not None else "")

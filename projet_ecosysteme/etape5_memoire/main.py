"""
Visualiseur pygame de l'étape 5 : on regarde la proie traverser les jours, les nuits et les saisons,
et sa mémoire travailler.

    python main.py                       # agent PPO + LSTM (resultats/ppo_lstm.pt)
    python main.py --agent mlp           # témoin sans mémoire
    python main.py --capture image.png   # enregistre une capture après 175 pas (de nuit) puis quitte (sans écran possible)

Commandes :
    ESPACE pause · + / - vitesse · N nouvel épisode
    A      agent suivant (GRU -> LSTM -> MLP -> fenêtre -> oracle)
    M      efface la mémoire de l'agent récurrent (amnésie)
    ÉCHAP  quitter

Dans l'arène : l'oasis de la saison en vert (la proie ne la voit pas !). La nuit, le fond s'assombrit
et les graines sont dessinées en transparence : la proie ne les voit plus. Sa trace est jaune le jour, bleue la nuit.
Panneau de droite : frise jour / nuit / saisons, état caché h du GRU au fil du temps (64 neurones,
une colonne par pas), probabilités π(a | passé) des 6 actions.
"""
import argparse
import os

import numpy as np
import pygame
import torch

import config_memoire as M
from environnement import CAUSES, actions_discretes
from evaluation_memoire import LIBELLES, charger
from ppo_memoire import AGENTS
from reseaux_memoire import ActeurCritiqueRecurrent
from saisons import est_nuit

C = M.C
PANNEAU = 440
FOND, SOL, ROCHER = (18, 22, 28), (30, 36, 44), (92, 98, 108)
GRAINE, TEXTE, GRIS = (110, 220, 120), (225, 230, 235), (120, 126, 134)
JAUNE, ROUGE, BLEU = (240, 200, 70), (235, 80, 70), (80, 160, 255)
COUL_JOUR, COUL_NUIT, NUIT_SOL, VERT = (230, 170, 40), (70, 100, 190), (16, 20, 34), (60, 120, 70)
VITESSES = [1, 2, 4, 8, 16]
ECHELLE = min(1.0, 860 / max(C.LARGEUR, C.HAUTEUR))
ORDRE = ["lstm", "gru", "mlp", "fenetre", "oracle"]


def ecran(p):
    return (int(p[0] * ECHELLE), int(p[1] * ECHELLE))


class App:
    def __init__(self, agent):
        pygame.init()
        self.W, self.H = int(C.LARGEUR * ECHELLE), int(C.HAUTEUR * ECHELLE)
        self.ecran = pygame.display.set_mode((self.W + PANNEAU, self.H))
        pygame.display.set_caption("Écosystème — Étape 5 : mémoire et saisons (GRU)")
        self.police = pygame.font.SysFont("consolas,dejavusansmono,monospace", 15)
        self.petite = pygame.font.SysFont("consolas,dejavusansmono,monospace", 12)
        self.horloge = pygame.time.Clock()
        self.pause, self.i_vitesse = False, 0
        self.historique = []
        self.choisir(agent)

    def choisir(self, agent):
        """Charge l'agent et recrée un monde du bon type (l'oracle et la fenêtre ont leurs propres observations)."""
        self.agent = agent
        self.ac = charger(agent)
        self.recurrent = isinstance(self.ac, ActeurCritiqueRecurrent)
        self.env = AGENTS[agent][0](1, rng=np.random.default_rng(C.EVAL_GRAINE))
        self.nouvel_episode()

    def nouvel_episode(self):
        self.obs = self.env.reinitialiser()
        self.etat = self.ac.etat_initial(1) if self.recurrent else None
        self.trace, self.memoires = [], []

    def decider(self):
        """-> probabilités des 6 actions ; met à jour l'état caché de l'agent récurrent."""
        x = torch.as_tensor(self.obs, dtype=torch.float32)
        with torch.no_grad():
            if self.recurrent:
                logits, _, self.etat = self.ac.pas(x, self.etat, torch.zeros(1))
                self.memoires.append(ActeurCritiqueRecurrent.memoire(self.etat)[0].numpy())
                return torch.softmax(logits, 1)[0].numpy()
            return self.ac.distribution(x).probs[0].numpy()

    def avancer(self, n):
        for _ in range(n):
            self.p = self.decider()
            self.trace.append((self.env.pos[0].copy(), bool(self.env.nuit[0])))
            self.obs, r, fini, infos = self.env.pas(actions_discretes([int(np.argmax(self.p))]))
            if fini[0]:
                self.historique.append((int(infos["graines"][0]), CAUSES[infos["cause"][0]]))
                self.nouvel_episode()

    # ------------------------------------------------------------ dessin
    def dessiner(self):
        e, s = self.env, self.ecran
        nuit = bool(e.nuit[0])
        s.fill(FOND)
        pygame.draw.rect(s, NUIT_SOL if nuit else SOL, (0, 0, self.W, self.H))
        pygame.draw.circle(s, VERT, ecran(e.oasis[0]), int(M.RAYON_OASIS * ECHELLE), 2)   # invisible pour la proie
        for (cx, cy, cr) in e.rochers:
            pygame.draw.circle(s, ROCHER, ecran((cx, cy)), int(cr * ECHELLE))
        for g in e.graines[0]:
            pygame.draw.circle(s, (45, 80, 55) if nuit else GRAINE, ecran(g), max(2, int(C.RAYON_GRAINE * ECHELLE)))
        for (p, n) in self.trace[-400:]:
            s.set_at(ecran(p), COUL_NUIT if n else COUL_JOUR)
        # les rayons de la proie (gris : rien, vert : graine — jamais la nuit —, rouge : prédateur)
        for k, off in enumerate(e.offsets):
            a = e.angle[0] + off
            d = min(e.dist_rayons[0, k], C.PROIE["portee"])
            coul = {1: GRAINE, 3: ROUGE}.get(int(e.type_rayons[0, k]), (70, 76, 86))
            pygame.draw.line(s, coul, ecran(e.pos[0]), ecran(e.pos[0] + d * np.array([np.cos(a), np.sin(a)])), 1)
        for p in range(e.P):
            pygame.draw.circle(s, ROUGE, ecran(e.pos_pred[0, p]), int(C.PREDATEUR["rayon"] * ECHELLE))
        u = np.array([np.cos(e.angle[0]), np.sin(e.angle[0])])
        clair = 0.4 + 0.6 * e.energie[0] / C.PROIE["energie_max"]
        pygame.draw.circle(s, tuple(int(c * clair) for c in JAUNE), ecran(e.pos[0]), int(C.PROIE["rayon"] * ECHELLE))
        pygame.draw.line(s, JAUNE, ecran(e.pos[0]), ecran(e.pos[0] + 16 * u), 2)
        self.dessiner_panneau()
        pygame.display.flip()

    def texte(self, txt, x, y, coul=TEXTE, police=None):
        self.ecran.blit((police or self.police).render(txt, True, coul), (x, y))

    def dessiner_panneau(self):
        e, x0, s = self.env, self.W + 16, self.ecran
        self.texte(f"Agent : {LIBELLES[self.agent]}   (A)", x0, 12)
        self.texte(f"t = {e.t[0]:4d}   graines : {e.graines_mangees[0]}   énergie {e.energie[0]:.2f}", x0, 34)
        # frise : jour / nuit, saisons, curseur du temps
        L = PANNEAU - 40
        for t0 in range(0, C.DUREE_EPISODE, M.CYCLE_JOUR):
            jour = M.CYCLE_JOUR - M.DUREE_NUIT
            pygame.draw.rect(s, COUL_JOUR, (x0 + t0 / C.DUREE_EPISODE * L, 62, jour / C.DUREE_EPISODE * L, 14))
            pygame.draw.rect(s, COUL_NUIT, (x0 + (t0 + jour) / C.DUREE_EPISODE * L, 62, M.DUREE_NUIT / C.DUREE_EPISODE * L, 14))
        for k in range(1, M.NB_SAISONS):
            xk = x0 + k * M.DUREE_SAISON / C.DUREE_EPISODE * L
            pygame.draw.line(s, (90, 200, 110), (xk, 58), (xk, 80), 3)
        xt = x0 + e.t[0] / C.DUREE_EPISODE * L
        pygame.draw.line(s, TEXTE, (xt, 56), (xt, 82), 2)
        self.texte(f"saison {e.saison[0] + 1}/{M.NB_SAISONS}  —  {'NUIT : graines invisibles' if est_nuit(e.t[0]) else 'jour'}",
                   x0, 82, COUL_NUIT if est_nuit(e.t[0]) else COUL_JOUR, self.petite)
        # mémoire : état caché h au fil du temps (64 lignes x 200 dernières colonnes)
        y = 100
        if self.recurrent and self.memoires:
            self.texte("Mémoire h (64 neurones, 200 derniers pas)  M : effacer", x0, y, GRIS, self.petite)
            h = np.array(self.memoires[-200:]).T                      # (64, n)
            img = np.zeros((h.shape[1], h.shape[0], 3))
            img[..., 0] = np.clip(h.T, 0, 1) * 255
            img[..., 2] = np.clip(-h.T, 0, 1) * 255
            img[..., 1] = 0.3 * np.abs(h.T) * 255
            surf = pygame.transform.scale(pygame.surfarray.make_surface(img.astype(np.uint8)), (2 * h.shape[1], 128))
            s.blit(surf, (x0, y + 18))
        else:
            self.texte("Cet agent n'a pas de mémoire.", x0, y, GRIS, self.petite)
        # probabilités des actions
        p = getattr(self, "p", np.full(C.N_ACTIONS, 1 / C.N_ACTIONS))
        self.texte("π(a | passé) :" if self.recurrent else "π(a | s) :", x0, 262)
        for k, (nom, v) in enumerate(zip(C.NOMS_ACTIONS, p)):
            yy = 286 + 22 * k
            pygame.draw.rect(s, BLEU if v == p.max() else GRIS, (x0 + 70, yy, int(220 * v) + 2, 15))
            self.texte(nom, x0, yy, police=self.petite)
            self.texte(f"{v:.2f}", x0 + 300, yy, police=self.petite)
        yy = 430
        self.texte("Derniers épisodes :", x0, yy)
        for g, cause in self.historique[-10:][::-1]:
            yy += 20
            self.texte(f"{g:3d} graines  ({cause})", x0, yy, GRIS, self.petite)
        if self.historique:
            moy = np.mean([g for g, _ in self.historique])
            self.texte(f"moyenne : {moy:.1f} graines sur {len(self.historique)} épisodes", x0, self.H - 60)
        self.texte("ESPACE pause  +/- vitesse  N nouvel épisode", x0, self.H - 30, GRIS, self.petite)

    # ------------------------------------------------------------ boucle
    def lancer(self, capture=None, pas_capture=175):
        if capture:
            self.avancer(pas_capture)
            self.dessiner()
            pygame.image.save(self.ecran, capture)
            pygame.quit()
            return
        while True:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                    pygame.quit(); return
                if ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_SPACE:
                        self.pause = not self.pause
                    elif ev.unicode == "+":
                        self.i_vitesse = min(self.i_vitesse + 1, len(VITESSES) - 1)
                    elif ev.unicode == "-":
                        self.i_vitesse = max(self.i_vitesse - 1, 0)
                    elif ev.key == pygame.K_n:
                        self.nouvel_episode()
                    elif ev.key == pygame.K_m and self.recurrent:
                        self.etat = self.ac.etat_initial(1)
                    elif ev.key == pygame.K_a:
                        suivants = [a for a in ORDRE if os.path.exists(os.path.join(M.RESULTATS, f"ppo_{a}.pt"))]
                        self.choisir(suivants[(suivants.index(self.agent) + 1) % len(suivants)])
            if not self.pause:
                self.avancer(VITESSES[self.i_vitesse])
            self.dessiner()
            self.horloge.tick(60)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=ORDRE, default="lstm")
    ap.add_argument("--capture", help="enregistre une capture d'écran puis quitte")
    args = ap.parse_args()
    if not os.path.exists(os.path.join(M.RESULTATS, f"ppo_{args.agent}.pt")):
        raise SystemExit(f"pas de modèle resultats/ppo_{args.agent}.pt : lancer d'abord python ppo_memoire.py --agent {args.agent}")
    App(args.agent).lancer(args.capture)

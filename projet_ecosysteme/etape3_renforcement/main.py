"""
Visualiseur pygame de l'étape 3 : on regarde jouer la proie entraînée par renforcement.

    python main.py                       # agent DQN (resultats/dqn.pt)
    python main.py --agent ppo           # agent PPO (resultats/ppo.pt)
    python main.py --agent neuro         # proie évoluée de l'étape 2, pour comparer
    python main.py --capture image.png   # enregistre une capture après 300 pas puis quitte (sans écran possible)

Commandes :
    ESPACE pause · + / - vitesse · N nouvel épisode
    A      agent suivant (DQN -> PPO -> neuroévolution -> hasard)
    ÉCHAP  quitter

Légende :
    rond jaune = la proie qui apprend ; gros ronds rouges = prédateurs (cerveaux évolués à l'étape 2)
    rayons : vert = graine, rouge = prédateur, gris = obstacle
    panneau : les 6 actions possibles avec leur score (Q(s,a) pour DQN, probabilité π(a|s) pour PPO)
"""
import argparse
import os

import numpy as np
import pygame
import torch

import config as C
from environnement import CAUSES, Mondes, actions_discretes, charger_cerveaux_etape2, mlp_etape2

ICI = os.path.dirname(os.path.abspath(__file__))
PANNEAU = 380
FOND, SOL, ROCHER = (18, 22, 28), (30, 36, 44), (92, 98, 108)
GRAINE, TEXTE, GRIS = (110, 220, 120), (225, 230, 235), (120, 126, 134)
JAUNE, ROUGE, BLEU = (240, 200, 70), (235, 80, 70), (80, 160, 255)
COULEUR_RAYON = {1: GRAINE, 2: GRIS, 3: ROUGE}
VITESSES = [1, 2, 4, 8, 16]
ECHELLE = min(1.0, 860 / max(C.LARGEUR, C.HAUTEUR))


def ecran(p):
    return (int(p[0] * ECHELLE), int(p[1] * ECHELLE))


def charger_agent(nom):
    """-> (politique obs -> actions continues, fonction scores obs -> (6,) ou None, libellé des scores)"""
    from reseaux import ActeurCritique, ReseauQ
    if nom == "dqn":
        q = ReseauQ(); q.load_state_dict(torch.load(os.path.join(ICI, "resultats", "dqn.pt")))

        def scores(o):
            return q(torch.as_tensor(o, dtype=torch.float32)).detach().numpy()[0]
        return lambda o: actions_discretes([int(np.argmax(scores(o)))]), scores, "Q(s, a)"
    if nom == "ppo":
        ac = ActeurCritique(); ac.load_state_dict(torch.load(os.path.join(ICI, "resultats", "ppo.pt")))

        def scores(o):
            return ac.distribution(torch.as_tensor(o, dtype=torch.float32)).probs.detach().numpy()[0]
        return lambda o: actions_discretes([int(np.argmax(scores(o)))]), scores, "π(a | s)"
    if nom == "neuro":
        g = charger_cerveaux_etape2()[1][:1]
        return lambda o: mlp_etape2(g, o, 12), None, ""
    rng = np.random.default_rng(0)
    return lambda o: actions_discretes(rng.integers(0, C.N_ACTIONS, 1)), None, ""


class App:
    AGENTS = ["dqn", "ppo", "neuro", "hasard"]

    def __init__(self, agent):
        pygame.init()
        self.W, self.H = int(C.LARGEUR * ECHELLE), int(C.HAUTEUR * ECHELLE)
        self.ecran = pygame.display.set_mode((self.W + PANNEAU, self.H))
        pygame.display.set_caption("Écosystème — Étape 3 : apprentissage par renforcement")
        self.police = pygame.font.SysFont("consolas,dejavusansmono,monospace", 15)
        self.petite = pygame.font.SysFont("consolas,dejavusansmono,monospace", 12)
        self.horloge = pygame.time.Clock()
        self.env = Mondes(1, rng=np.random.default_rng(C.EVAL_GRAINE))
        self.obs = self.env.reinitialiser()
        self.pause, self.i_vitesse = False, 0
        self.historique = []                     # (graines, cause) des épisodes terminés
        self.choisir(agent)

    def choisir(self, agent):
        self.agent = agent
        try:
            self.politique, self.scores, self.libelle = charger_agent(agent)
        except FileNotFoundError:
            print(f"pas de modèle entraîné pour {agent} : lancer d'abord l'entraînement")
            self.politique, self.scores, self.libelle = charger_agent("hasard")
            self.agent = "hasard"

    def avancer(self, n):
        for _ in range(n):
            self.obs, r, fini, infos = self.env.pas(self.politique(self.obs))
            if fini[0]:
                self.historique.append((int(infos["graines"][0]), CAUSES[infos["cause"][0]]))

    # ------------------------------------------------------------ dessin
    def dessiner(self):
        e, s = self.env, self.ecran
        s.fill(FOND)
        pygame.draw.rect(s, SOL, (0, 0, self.W, self.H))
        for (cx, cy, cr) in e.rochers:
            pygame.draw.circle(s, ROCHER, ecran((cx, cy)), int(cr * ECHELLE))
        for g in e.graines[0]:
            pygame.draw.circle(s, GRAINE, ecran(g), max(2, int(C.RAYON_GRAINE * ECHELLE)))
        # rayons de la proie
        a = e.angle[0] + e.offsets
        for k in range(len(a)):
            d = e.dist_rayons[0, k]
            fin = e.pos[0] + d * np.array([np.cos(a[k]), np.sin(a[k])])
            pygame.draw.line(s, COULEUR_RAYON.get(int(e.type_rayons[0, k]), (60, 66, 74)), ecran(e.pos[0]), ecran(fin), 1)
        for p in range(e.P):
            pygame.draw.circle(s, ROUGE, ecran(e.pos_pred[0, p]), int(C.PREDATEUR["rayon"] * ECHELLE))
            bout = e.pos_pred[0, p] + 16 * np.array([np.cos(e.angle_pred[0, p]), np.sin(e.angle_pred[0, p])])
            pygame.draw.line(s, ROUGE, ecran(e.pos_pred[0, p]), ecran(bout), 2)
        clair = 0.4 + 0.6 * e.energie[0] / C.PROIE["energie_max"]
        pygame.draw.circle(s, tuple(int(c * clair) for c in JAUNE), ecran(e.pos[0]), int(C.PROIE["rayon"] * ECHELLE))
        self.dessiner_panneau()
        pygame.display.flip()

    def texte(self, txt, x, y, coul=TEXTE, police=None):
        self.ecran.blit((police or self.police).render(txt, True, coul), (x, y))

    def dessiner_panneau(self):
        e, x0 = self.env, self.W + 16
        self.texte(f"Agent : {self.agent.upper()}   (A pour changer)", x0, 14)
        self.texte(f"t = {e.t[0]:4d} / {C.DUREE_EPISODE}   graines : {e.graines_mangees[0]}", x0, 40)
        self.texte(f"énergie {e.energie[0]:.2f}   vitesse x{VITESSES[self.i_vitesse]}", x0, 62)
        if self.scores is not None:
            sc = self.scores(self.obs)
            self.texte(f"Scores des actions : {self.libelle}", x0, 100)
            lo, hi = sc.min(), sc.max()
            for k, (nom, v) in enumerate(zip(C.NOMS_ACTIONS, sc)):
                y = 128 + 26 * k
                larg = int(200 * (v - lo) / (hi - lo + 1e-9)) + 2
                pygame.draw.rect(self.ecran, BLEU if v == hi else GRIS, (x0 + 80, y, larg, 18))
                self.texte(nom, x0, y, police=self.petite)
                self.texte(f"{v:.2f}", x0 + 290, y, police=self.petite)
        y = 300
        self.texte("Derniers épisodes :", x0, y)
        for g, cause in self.historique[-12:][::-1]:
            y += 20
            self.texte(f"{g:3d} graines  ({cause})", x0, y, GRIS, self.petite)
        if self.historique:
            moy = np.mean([g for g, _ in self.historique])
            self.texte(f"moyenne : {moy:.1f} graines sur {len(self.historique)} épisodes", x0, self.H - 60)
        self.texte("ESPACE pause  +/- vitesse  N nouvel épisode", x0, self.H - 30, GRIS, self.petite)

    # ------------------------------------------------------------ boucle
    def lancer(self, capture=None, pas_capture=300):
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
                        self.obs = self.env.reinitialiser()
                    elif ev.key == pygame.K_a:
                        self.choisir(self.AGENTS[(self.AGENTS.index(self.agent) + 1) % len(self.AGENTS)])
            if not self.pause:
                self.avancer(VITESSES[self.i_vitesse])
            self.dessiner()
            self.horloge.tick(60)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=App.AGENTS, default="dqn")
    ap.add_argument("--capture", help="enregistre une capture d'écran puis quitte")
    args = ap.parse_args()
    App(args.agent).lancer(args.capture)

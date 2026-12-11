"""
Visualiseur pygame de l'étape 4 : on regarde jouer la proie qui voit en pixels, et ce qu'elle voit.

    python main.py                       # agent PPO + CNN (resultats/ppo_cnn.pt)
    python main.py --agent mlp           # agent PPO + MLP sur les pixels (témoin)
    python main.py --agent capteurs      # agent PPO de l'étape 3 (28 capteurs), pour comparer
    python main.py --capture image.png   # enregistre une capture après 300 pas puis quitte (sans écran possible)

Commandes :
    ESPACE pause · + / - vitesse · N nouvel épisode
    A      agent suivant (CNN -> MLP -> capteurs)
    ÉCHAP  quitter

Panneau de droite :
    l'image 32 x 32 reçue par la proie (vert = graine, gris = obstacle, rouge = prédateur ; haut = devant),
    les 16 cartes d'activation de la 1re convolution (pour l'agent CNN),
    la probabilité π(a | s) de chacune des 6 actions.
"""
import argparse
import os

import numpy as np
import pygame
import torch

import config_vision as V
from environnement import CAUSES, Mondes, actions_discretes
from evaluation_vision import charger
from figures_vision import image_rgb
from reseaux import ActeurCritique
from vision import MondesVision

C = V.C
PANNEAU = 420
FOND, SOL, ROCHER = (18, 22, 28), (30, 36, 44), (92, 98, 108)
GRAINE, TEXTE, GRIS = (110, 220, 120), (225, 230, 235), (120, 126, 134)
JAUNE, ROUGE, BLEU, VIOLET = (240, 200, 70), (235, 80, 70), (80, 160, 255), (150, 110, 230)
VITESSES = [1, 2, 4, 8, 16]
ECHELLE = min(1.0, 860 / max(C.LARGEUR, C.HAUTEUR))
AGENTS = ["cnn", "mlp", "capteurs"]


def ecran(p):
    return (int(p[0] * ECHELLE), int(p[1] * ECHELLE))


def charger_agent(nom):
    """-> réseau acteur-critique et fonction qui donne son entrée à partir des mondes"""
    if nom == "capteurs":
        ac = ActeurCritique(); ac.load_state_dict(torch.load(V.MODELE_ETAPE3))
        return ac, lambda env, obs: Mondes.observer(env)             # les 28 capteurs de l'étape 3
    return charger(nom), lambda env, obs: obs


def surface_image(rgb, zoom):
    """(n, n, 3) dans [0, 1] -> surface pygame agrandie (pixels bien visibles)"""
    s = pygame.surfarray.make_surface((np.transpose(rgb, (1, 0, 2)) * 255).astype(np.uint8))
    return pygame.transform.scale(s, (rgb.shape[1] * zoom, rgb.shape[0] * zoom))


class App:
    def __init__(self, agent):
        pygame.init()
        self.W, self.H = int(C.LARGEUR * ECHELLE), int(C.HAUTEUR * ECHELLE)
        self.ecran = pygame.display.set_mode((self.W + PANNEAU, self.H))
        pygame.display.set_caption("Écosystème — Étape 4 : vision par pixels (CNN)")
        self.police = pygame.font.SysFont("consolas,dejavusansmono,monospace", 15)
        self.petite = pygame.font.SysFont("consolas,dejavusansmono,monospace", 12)
        self.horloge = pygame.time.Clock()
        self.env = MondesVision(1, rng=np.random.default_rng(C.EVAL_GRAINE))
        self.obs = self.env.reinitialiser()
        self.pause, self.i_vitesse = False, 0
        self.historique = []
        self.choisir(agent)

    def choisir(self, agent):
        self.agent = agent
        self.ac, self.entree = charger_agent(agent)

    def probas(self):
        with torch.no_grad():
            x = torch.as_tensor(self.entree(self.env, self.obs), dtype=torch.float32)
            return self.ac.distribution(x).probs.numpy()[0]

    def avancer(self, n):
        for _ in range(n):
            a = int(np.argmax(self.probas()))
            self.obs, r, fini, infos = self.env.pas(actions_discretes([a]))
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
        # le carré vu par la proie, tourné avec elle
        a, h = e.angle[0], V.COTE_VUE / 2
        u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        coins = [ecran(e.pos[0] + s1 * h * u + s2 * h * v) for s1, s2 in ((1, -1), (1, 1), (-1, 1), (-1, -1))]
        pygame.draw.polygon(s, VIOLET, coins, 1)
        for p in range(e.P):
            pygame.draw.circle(s, ROUGE, ecran(e.pos_pred[0, p]), int(C.PREDATEUR["rayon"] * ECHELLE))
        clair = 0.4 + 0.6 * e.energie[0] / C.PROIE["energie_max"]
        pygame.draw.circle(s, tuple(int(c * clair) for c in JAUNE), ecran(e.pos[0]), int(C.PROIE["rayon"] * ECHELLE))
        pygame.draw.line(s, JAUNE, ecran(e.pos[0]), ecran(e.pos[0] + 16 * u), 2)
        self.dessiner_panneau()
        pygame.display.flip()

    def texte(self, txt, x, y, coul=TEXTE, police=None):
        self.ecran.blit((police or self.police).render(txt, True, coul), (x, y))

    def dessiner_panneau(self):
        e, x0 = self.env, self.W + 16
        self.texte(f"Agent : PPO {self.agent.upper()}   (A pour changer)", x0, 12)
        self.texte(f"t = {e.t[0]:4d}   graines : {e.graines_mangees[0]}   énergie {e.energie[0]:.2f}", x0, 34)
        # ce que voit la proie
        self.texte("Image vue (haut = devant)", x0, 62, GRIS, self.petite)
        self.ecran.blit(surface_image(image_rgb(e.image[0]), 5), (x0, 80))
        # cartes de la 1re convolution
        if self.agent == "cnn":
            self.texte("1re convolution", x0 + 176, 62, GRIS, self.petite)
            with torch.no_grad():
                img, _ = self.ac.encodeur.images(torch.as_tensor(self.obs))
                cartes = torch.relu(self.ac.encodeur.convolutions[0](img))[0].numpy()
            cartes = cartes / (cartes.max() + 1e-9)
            for k, c in enumerate(cartes):
                rgb = np.stack([c, 0.6 * c, np.sqrt(c)], axis=-1)
                self.ecran.blit(surface_image(rgb, 2), (x0 + 176 + (k % 4) * 34, 80 + (k // 4) * 34))
        # probabilités des actions
        p = self.probas()
        self.texte("π(a | s) :", x0, 252)
        for k, (nom, v) in enumerate(zip(C.NOMS_ACTIONS, p)):
            y = 276 + 24 * k
            pygame.draw.rect(self.ecran, BLEU if v == p.max() else GRIS, (x0 + 70, y, int(220 * v) + 2, 16))
            self.texte(nom, x0, y, police=self.petite)
            self.texte(f"{v:.2f}", x0 + 300, y, police=self.petite)
        y = 432
        self.texte("Derniers épisodes :", x0, y)
        for g, cause in self.historique[-10:][::-1]:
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
                        self.choisir(AGENTS[(AGENTS.index(self.agent) + 1) % len(AGENTS)])
            if not self.pause:
                self.avancer(VITESSES[self.i_vitesse])
            self.dessiner()
            self.horloge.tick(60)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=AGENTS, default="cnn")
    ap.add_argument("--capture", help="enregistre une capture d'écran puis quitte")
    args = ap.parse_args()
    if not os.path.exists(os.path.join(V.RESULTATS, f"ppo_{args.agent}.pt")) and args.agent != "capteurs":
        raise SystemExit(f"pas de modèle resultats/ppo_{args.agent}.pt : lancer d'abord python ppo_vision.py --reseau {args.agent}")
    App(args.agent).lancer(args.capture)

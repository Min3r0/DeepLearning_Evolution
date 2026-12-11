"""
Visualiseur pygame de l'écosystème proies / prédateurs.

    python main.py                                   # nouvel écosystème (cerveaux aléatoires)
    python main.py --charger resultats/etat_final.npz   # reprendre l'écosystème de référence évolué

Commandes :
    ESPACE pause · + / - vitesse · T turbo (calcule sans dessiner)
    R      rayons : créature sélectionnée / aucun
    V      afficher les champs de vision des prédateurs
    clic   sélectionner une créature (son cerveau s'affiche)
    S      sauvegarder l'état dans « resultats_visuel/etat.npz »
    ÉCHAP  quitter

Légende :
    petits ronds jaunes = proies (plus clair = plus d'énergie) ; gros ronds rouges = prédateurs
    points verts = graines ; rayons : vert = nourriture, rouge = danger (prédateur), gris = obstacle
    courbes : proies (jaune), prédateurs (rouge), graines au sol (vert) ; à droite : diagramme de phase
"""
import argparse
import os

import numpy as np
import pygame

import config as C
from cerveau import decouper
from monde import Ecosysteme

PANNEAU = 460
FOND = (18, 22, 28)
SOL = (30, 36, 44)
ROCHER = (92, 98, 108)
GRAINE = (110, 220, 120)
TEXTE = (225, 230, 235)
GRIS = (120, 126, 134)
JAUNE = (240, 200, 70)
ROUGE = (235, 80, 70)
BLEU = (80, 160, 255)
VITESSES = [1, 2, 4, 8, 16, 32]
ECHELLE = min(1.0, 860 / max(C.LARGEUR, C.HAUTEUR))   # le monde est réduit s'il est plus grand que l'écran


def couleur_activation(a):
    a = float(np.clip(a, -1, 1))
    base = np.array([50, 55, 62])
    cible = np.array(BLEU) if a > 0 else np.array(ROUGE)
    return tuple((base + (cible - base) * abs(a)).astype(int))


def ecran(p):
    return (int(p[0] * ECHELLE), int(p[1] * ECHELLE))


class App:
    def __init__(self, eco):
        pygame.init()
        self.W = int(C.LARGEUR * ECHELLE)
        self.H = int(C.HAUTEUR * ECHELLE)
        self.ecran = pygame.display.set_mode((self.W + PANNEAU, max(self.H, 760)))
        pygame.display.set_caption("Écosystème — Étape 2 : proies et prédateurs")
        self.police = pygame.font.SysFont("consolas,dejavusansmono,monospace", 15)
        self.petite = pygame.font.SysFont("consolas,dejavusansmono,monospace", 12)
        self.horloge = pygame.time.Clock()
        self.eco = eco
        self.histo = []                 # (t, proies, prédateurs, graines)
        self.pause = False
        self.i_vitesse = 1
        self.turbo = False
        self.rayons = True
        self.vision = False
        self.selection = None           # (espèce, indice)

    # ------------------------------------------------------------ simulation
    def avancer(self, n):
        for _ in range(n):
            self.eco.pas()
            if self.eco.t % 20 == 0:
                self.histo.append((self.eco.t, self.eco.proies.n, self.eco.preds.n,
                                   int(self.eco.graine_active.sum())))
                self.histo = self.histo[-1500:]

    def suivie(self):
        """Créature dont on affiche le cerveau : sélection si vivante, sinon la proie avec le plus d'enfants."""
        if self.selection:
            E, i = self.selection
            if E.vivant[i]:
                return E, i
        Q = self.eco.proies
        if Q.n:
            return Q, int(np.argmax(np.where(Q.vivant, Q.enfants * 10000 + Q.age, -1)))
        return None, None

    # ------------------------------------------------------------ dessin
    def texte(self, s, x, y, col=TEXTE, police=None):
        self.ecran.blit((police or self.police).render(s, True, col), (x, y))

    def dessiner_monde(self, E_s, i_s):
        e, eco = self.ecran, self.eco
        pygame.draw.rect(e, SOL, (0, 0, self.W, self.H))
        for (x, y, r) in eco.rochers:
            pygame.draw.circle(e, ROCHER, ecran((x, y)), int(r * ECHELLE))
        for (x, y) in eco.graines[eco.graine_active]:
            pygame.draw.circle(e, GRAINE, ecran((x, y)), max(2, int(C.RAYON_GRAINE * ECHELLE)))

        if self.rayons and E_s is not None:
            for k, off in enumerate(E_s.offsets):
                a = E_s.angle[i_s] + off
                d = min(E_s.dist_rayons[i_s, k], E_s.p["portee"])
                fin = E_s.pos[i_s] + d * np.array([np.cos(a), np.sin(a)])
                t = E_s.type_rayons[i_s, k]
                col = {1: GRAINE if E_s is eco.proies else JAUNE, 2: GRIS, 3: ROUGE}.get(t, (62, 68, 76))
                pygame.draw.line(e, col, ecran(E_s.pos[i_s]), ecran(fin), 2 if t else 1)

        P = eco.preds
        if self.vision:
            for i in np.flatnonzero(P.vivant):
                for off in (P.offsets[0], P.offsets[-1]):
                    a = P.angle[i] + off
                    fin = P.pos[i] + P.p["portee"] * np.array([np.cos(a), np.sin(a)])
                    pygame.draw.line(e, (90, 50, 50), ecran(P.pos[i]), ecran(fin), 1)

        for E, base in ((eco.proies, JAUNE), (P, ROUGE)):
            r = max(3, int(E.p["rayon"] * ECHELLE))
            for i in np.flatnonzero(E.vivant):
                niveau = min(E.energie[i] / E.p["seuil_repro"], 1)
                col = tuple(int(c * (0.45 + 0.55 * niveau)) for c in base)
                pygame.draw.circle(e, col, ecran(E.pos[i]), r)
                nez = E.pos[i] + 1.7 * E.p["rayon"] * np.array([np.cos(E.angle[i]), np.sin(E.angle[i])])
                pygame.draw.line(e, (15, 15, 15), ecran(E.pos[i]), ecran(nez), 2)
        if E_s is not None:
            pygame.draw.circle(e, (255, 255, 255), ecran(E_s.pos[i_s]), int(E_s.p["rayon"] * ECHELLE) + 6, 1)

    def dessiner_courbes(self, x, y, w, h):
        e = self.ecran
        pygame.draw.rect(e, (28, 33, 40), (x, y, w, h))
        if len(self.histo) < 2:
            self.texte("(courbes en cours…)", x + 6, y + h // 2, GRIS, self.petite)
            return
        H = np.array(self.histo, float)
        larg_c = int(w * 0.64)
        haut = max(H[:, 1].max(), H[:, 3].max(), 1)
        for col_i, col, echelle in ((3, GRAINE, haut), (1, JAUNE, haut), (2, ROUGE, max(H[:, 2].max(), 1))):
            pts = [(x + 4 + (larg_c - 8) * k / (len(H) - 1), y + h - 6 - (h - 24) * v / echelle)
                   for k, v in enumerate(H[:, col_i])]
            pygame.draw.lines(e, col, False, pts, 2)
        self.texte("populations", x + 4, y + 2, GRIS, self.petite)
        # diagramme de phase : x = proies, y = prédateurs
        px, pw = x + larg_c + 8, w - larg_c - 12
        pygame.draw.rect(e, (22, 26, 32), (px, y + 16, pw, h - 20))
        mq, mp = max(H[:, 1].max(), 1), max(H[:, 2].max(), 1)
        pts = [(px + 3 + (pw - 6) * q / mq, y + h - 6 - (h - 26) * p / mp) for q, p in H[:, 1:3]]
        pygame.draw.lines(e, (200, 150, 120), False, pts, 1)
        pygame.draw.circle(e, (255, 255, 255), (int(pts[-1][0]), int(pts[-1][1])), 3)
        self.texte("phase", px + 2, y + 2, GRIS, self.petite)

    def dessiner_cerveau(self, E, i, x, y, w, h):
        W1, b1, W2, b2 = decouper(E.genomes[i:i + 1], E.n_in, E.n_h)
        W1, W2 = W1[0], W2[0]
        n_in, n_h, n_out = W1.shape[0], W1.shape[1], W2.shape[1]
        cols = [x + 40, x + w // 2, x + w - 60]

        def ys(n):
            return [y + 6 + (h - 12) * (k + 0.5) / n for k in range(n)]

        y_in, y_h, y_out = ys(n_in), ys(n_h), ys(n_out)
        e = self.ecran
        for a in range(n_in):
            for b in range(n_h):
                wgt = W1[a, b]
                if abs(wgt) > 0.3:
                    pygame.draw.line(e, BLEU if wgt > 0 else ROUGE, (cols[0], y_in[a]), (cols[1], y_h[b]),
                                     max(1, int(abs(wgt) * 1.5)))
        for b in range(n_h):
            for c in range(n_out):
                wgt = W2[b, c]
                pygame.draw.line(e, BLEU if wgt > 0 else ROUGE, (cols[1], y_h[b]), (cols[2], y_out[c]),
                                 max(1, int(abs(wgt) * 1.5)))
        R = E.R
        lettres = ["G", "O", "P"] if E is self.eco.proies else ["Q", "O"]
        noms = [f"{l}{k + 1}" for l in lettres for k in range(R)] + ["E"]
        for a in range(n_in):
            pygame.draw.circle(e, couleur_activation(E.X[i, a]), (cols[0], int(y_in[a])), 5)
            if R <= 7 or a % 2 == 0 or a == n_in - 1:
                self.texte(noms[a], x, int(y_in[a]) - 7, GRIS, self.petite)
        for b in range(n_h):
            pygame.draw.circle(e, couleur_activation(E.cachee[i, b]), (cols[1], int(y_h[b])), 8)
        for c, nom in enumerate(["rotation", "vitesse"]):
            pygame.draw.circle(e, couleur_activation(E.actions[i, c]), (cols[2], int(y_out[c])), 10)
            self.texte(nom, cols[2] - 22, int(y_out[c]) + 13, TEXTE, self.petite)
            self.texte(f"{E.actions[i, c]:+.2f}", cols[2] - 22, int(y_out[c]) + 26, JAUNE, self.petite)

    def dessiner_panneau(self, E_s, i_s):
        eco = self.eco
        Q, P = eco.proies, eco.preds
        x0 = self.W + 14
        pygame.draw.rect(self.ecran, FOND, (self.W, 0, PANNEAU, self.ecran.get_height()))
        etat = "PAUSE" if self.pause else ("TURBO" if self.turbo else f"x{VITESSES[self.i_vitesse]}")
        self.texte(f"t = {eco.t}   [{etat}]", x0, 10, JAUNE)
        if eco.t < C.INTRODUCTION_PREDATEURS:
            self.texte(f"prédateurs introduits à t = {C.INTRODUCTION_PREDATEURS}", x0, 30, ROUGE, self.petite)
        gq = Q.generation[Q.vivant].mean() if Q.n else 0
        gp = P.generation[P.vivant].mean() if P.n else 0
        self.texte(f"Proies      {Q.n:3d}   gén. moy. {gq:5.1f}", x0, 46, JAUNE)
        self.texte(f"Prédateurs  {P.n:3d}   gén. moy. {gp:5.1f}", x0, 64, ROUGE)
        self.texte(f"Graines au sol {int(eco.graine_active.sum())}/{C.GRAINES_MAX}", x0, 82, GRAINE)
        self.texte(f"Morts proies* : faim {Q.morts['faim']}  mangées {Q.morts['prédation']}  "
                   f"vieillesse {Q.morts['vieillesse']}", x0, 100, GRIS, self.petite)
        self.texte(f"Morts préd.* : faim {P.morts['faim']}  vieillesse {P.morts['vieillesse']}"
                   f"   immigrants {Q.immigrants}/{P.immigrants}", x0, 114, GRIS, self.petite)
        self.texte("* depuis le lancement de la fenêtre", x0, 126, (90, 96, 104), self.petite)
        self.dessiner_courbes(x0, 142, PANNEAU - 26, 142)
        if E_s is not None:
            nom = "Proie" if E_s is Q else "Prédateur"
            self.texte(f"{nom} #{i_s}  gén. {E_s.generation[i_s]}  âge {E_s.age[i_s]}  "
                       f"enfants {E_s.enfants[i_s]}  repas {E_s.repas[i_s]}", x0, 294, TEXTE, self.petite)
            self.dessiner_cerveau(E_s, i_s, x0, 312, PANNEAU - 26, self.ecran.get_height() - 360)
        h = self.ecran.get_height()
        self.texte("ESPACE pause  +/- vitesse  T turbo  R rayons  V vision", x0, h - 34, GRIS, self.petite)
        self.texte("clic sélection  S sauver  ÉCHAP quitter", x0, h - 18, GRIS, self.petite)

    # ------------------------------------------------------------ boucle
    def boucle(self):
        while True:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                    pygame.quit()
                    return
                if ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_SPACE:
                        self.pause = not self.pause
                    elif ev.key in (pygame.K_PLUS, pygame.K_KP_PLUS, pygame.K_EQUALS):
                        self.i_vitesse = min(self.i_vitesse + 1, len(VITESSES) - 1)
                    elif ev.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        self.i_vitesse = max(self.i_vitesse - 1, 0)
                    elif ev.key == pygame.K_t:
                        self.turbo = not self.turbo
                    elif ev.key == pygame.K_r:
                        self.rayons = not self.rayons
                    elif ev.key == pygame.K_v:
                        self.vision = not self.vision
                    elif ev.key == pygame.K_s:
                        os.makedirs("resultats_visuel", exist_ok=True)
                        self.eco.sauver("resultats_visuel/etat.npz")
                        print("Sauvegardé : resultats_visuel/etat.npz")
                if ev.type == pygame.MOUSEBUTTONDOWN and ev.pos[0] < self.W:
                    m = np.array(ev.pos) / ECHELLE
                    meilleur = None
                    for E in (self.eco.proies, self.eco.preds):
                        d = np.linalg.norm(E.pos - m, axis=1)
                        d[~E.vivant] = np.inf
                        if len(d) and d.min() < 30 and (meilleur is None or d.min() < meilleur[0]):
                            meilleur = (d.min(), E, int(np.argmin(d)))
                    if meilleur:
                        self.selection = (meilleur[1], meilleur[2])

            if not self.pause:
                self.avancer(200 if self.turbo else VITESSES[self.i_vitesse])
            E_s, i_s = self.suivie()
            self.dessiner_monde(E_s, i_s)
            self.dessiner_panneau(E_s, i_s)
            pygame.display.flip()
            self.horloge.tick(60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--charger", help="état sauvegardé (.npz) : resultats/etat_final.npz")
    args = ap.parse_args()
    eco = Ecosysteme.charger(args.charger) if args.charger else Ecosysteme()
    App(eco).boucle()


if __name__ == "__main__":
    main()

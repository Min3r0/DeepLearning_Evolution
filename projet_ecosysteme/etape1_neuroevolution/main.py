"""
Visualiseur pygame : regarde l'évolution se faire en direct.

    python main.py                                  # départ de zéro (cerveaux aléatoires)
    python main.py --charger resultats/population_finale.npz   # reprendre une population entraînée

Commandes :
    ESPACE   pause / reprise
    + / -    accélérer / ralentir (pas de simulation par image)
    T        mode turbo (calcule sans dessiner, affiche un aperçu de temps en temps)
    R        rayons : créature sélectionnée seulement / toutes / aucun
    clic     sélectionner une créature (son cerveau s'affiche à droite)
    S        sauvegarder la population + les stats dans « resultats_visuel/ »
    ÉCHAP    quitter

Légende :
    cercle orange→jaune = énergie (jaune = pleine) ; anneau doré = élite de la génération précédente
    rayon vert = voit une graine ; rayon rouge = voit un obstacle
    cerveau : bleu = poids positif, rouge = poids négatif ; épaisseur = |poids| ;
              couleur des neurones = activation (-1 rouge ... +1 bleu)
"""
import argparse
import csv
import os

import numpy as np
import pygame

import config as C
from cerveau import decouper, genomes_aleatoires
from evolution import nouvelle_generation
from monde import Monde
from simulation import pas, statistiques

PANNEAU = 440
FOND = (18, 22, 28)
SOL = (32, 38, 46)
ROCHER = (92, 98, 108)
GRAINE = (110, 220, 120)
TEXTE = (225, 230, 235)
GRIS = (120, 126, 134)
OR = (240, 196, 70)
BLEU = (80, 160, 255)
ROUGE = (240, 90, 80)
VITESSES = [1, 2, 4, 8, 16, 32]


def couleur_activation(a):
    """-1 -> rouge, 0 -> gris foncé, +1 -> bleu"""
    a = float(np.clip(a, -1, 1))
    base = np.array([50, 55, 62])
    cible = np.array(BLEU) if a > 0 else np.array(ROUGE)
    return tuple((base + (cible - base) * abs(a)).astype(int))


class App:
    def __init__(self, genomes):
        pygame.init()
        self.ecran = pygame.display.set_mode((C.LARGEUR + PANNEAU, C.HAUTEUR))
        pygame.display.set_caption("Écosystème — Étape 1 : neuroévolution")
        self.police = pygame.font.SysFont("consolas,dejavusansmono,monospace", 15)
        self.petite = pygame.font.SysFont("consolas,dejavusansmono,monospace", 12)
        self.horloge = pygame.time.Clock()
        self.rng = np.random.default_rng(C.GRAINE_ALEATOIRE)
        self.genomes = genomes if genomes is not None else genomes_aleatoires(C.NB_CREATURES, self.rng)
        self.generation = 0
        self.elite = np.array([], dtype=int)
        self.stats = []
        self.pause = False
        self.i_vitesse = 0
        self.turbo = False
        self.mode_rayons = 0            # 0 sélection, 1 toutes, 2 aucun
        self.selection = None
        self.nouveau_monde()

    # ------------------------------------------------------------ simulation
    def nouveau_monde(self):
        self.monde = Monde(len(self.genomes), self.rng)
        self.X, self.cachee, self.actions = pas(self.monde, self.genomes)

    def fin_generation(self):
        s = statistiques(self.generation, self.monde)
        self.stats.append(s)
        print(f"gén {self.generation:3d} | graines max {s['graines_max']:3d} | "
              f"moy {s['graines_moyenne']:5.2f} | survivants {s['survivants_fin']}")
        self.genomes, self.elite = nouvelle_generation(self.genomes, self.monde.fitness(), self.rng)
        # après nouvelle_generation, les élites sont rangées en tête : indices 0..n_elite-1
        self.elite = np.arange(len(self.elite))
        self.generation += 1
        self.selection = None
        self.nouveau_monde()

    def avancer(self, n):
        for _ in range(n):
            if self.monde.termine():
                self.fin_generation()
            self.X, self.cachee, self.actions = pas(self.monde, self.genomes)

    def sauvegarder(self):
        os.makedirs("resultats_visuel", exist_ok=True)
        np.savez("resultats_visuel/population_finale.npz", genomes=self.genomes)
        if self.stats:
            with open("resultats_visuel/stats.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(self.stats[0].keys()))
                w.writeheader()
                w.writerows(self.stats)
        print("Sauvegardé dans resultats_visuel/")

    # ------------------------------------------------------------ dessin du monde
    def creature_suivie(self):
        m = self.monde
        if self.selection is not None and m.vivant[self.selection]:
            return self.selection
        if m.vivant.any():
            score = np.where(m.vivant, m.graines, -1)
            return int(np.argmax(score))
        return 0

    def dessiner_monde(self, suivie):
        m = self.monde
        e = self.ecran
        pygame.draw.rect(e, SOL, (0, 0, C.LARGEUR, C.HAUTEUR))
        for (x, y, r) in m.rochers:
            pygame.draw.circle(e, ROCHER, (int(x), int(y)), int(r))
        for (x, y) in m.nourriture:
            pygame.draw.circle(e, GRAINE, (int(x), int(y)), C.RAYON_NOURRITURE)

        if self.mode_rayons != 2:
            qui = [suivie] if self.mode_rayons == 0 else np.flatnonzero(m.vivant)
            for i in qui:
                for k, off in enumerate(m.offsets):
                    a = m.angle[i] + off
                    d = m.dist_rayons[i, k]
                    fin = m.pos[i] + d * np.array([np.cos(a), np.sin(a)])
                    t = m.type_rayons[i, k]
                    col = GRAINE if t == 1 else ROUGE if t == 2 else (70, 76, 84)
                    pygame.draw.line(e, col, m.pos[i].astype(int), fin.astype(int), 2 if t else 1)

        for i in range(m.n):
            p = m.pos[i].astype(int)
            if not m.vivant[i]:
                pygame.draw.circle(e, (70, 70, 74), p, 4)
                continue
            niveau = min(m.energie[i] / C.ENERGIE_INITIALE, 1)
            col = (240, int(110 + 120 * niveau), int(60 * niveau))
            pygame.draw.circle(e, col, p, C.RAYON_CREATURE)
            if i in self.elite:
                pygame.draw.circle(e, OR, p, C.RAYON_CREATURE + 3, 2)
            nez = m.pos[i] + 1.6 * C.RAYON_CREATURE * np.array([np.cos(m.angle[i]), np.sin(m.angle[i])])
            pygame.draw.line(e, (20, 20, 20), p, nez.astype(int), 2)
        if m.vivant[suivie]:
            pygame.draw.circle(e, (255, 255, 255), m.pos[suivie].astype(int), C.RAYON_CREATURE + 7, 1)

    # ------------------------------------------------------------ panneau
    def texte(self, s, x, y, col=TEXTE, police=None):
        self.ecran.blit((police or self.police).render(s, True, col), (x, y))

    def dessiner_panneau(self, suivie):
        m = self.monde
        x0 = C.LARGEUR + 16
        pygame.draw.rect(self.ecran, FOND, (C.LARGEUR, 0, PANNEAU, C.HAUTEUR))
        etat = "PAUSE" if self.pause else ("TURBO" if self.turbo else f"x{VITESSES[self.i_vitesse]}")
        self.texte(f"Génération {self.generation}   [{etat}]", x0, 12, OR)
        self.texte(f"Pas {m.t}/{C.DUREE_GENERATION}   vivantes {m.vivant.sum()}/{m.n}", x0, 34)
        self.texte(f"Graines mangées : total {m.graines.sum()}  max {m.graines.max()}", x0, 54)
        self.dessiner_courbe(x0, 84, PANNEAU - 32, 170)
        self.texte(f"Créature #{suivie}  graines {m.graines[suivie]}  énergie {m.energie[suivie]:.2f}"
                   + ("  (élite)" if suivie in self.elite else ""), x0, 272)
        self.dessiner_cerveau(suivie, x0, 296, PANNEAU - 32, 440)
        self.texte("ESPACE pause  +/- vitesse  T turbo", x0, C.HAUTEUR - 42, GRIS, self.petite)
        self.texte("R rayons  clic sélection  S sauver  ÉCHAP", x0, C.HAUTEUR - 24, GRIS, self.petite)

    def dessiner_courbe(self, x, y, w, h):
        e = self.ecran
        pygame.draw.rect(e, (28, 33, 40), (x, y, w, h))
        self.texte("graines par génération : max (or) / moyenne (bleu)", x + 4, y + 4, GRIS, self.petite)
        if len(self.stats) < 2:
            self.texte("(la courbe apparaît après 2 générations)", x + 4, y + h // 2, GRIS, self.petite)
            return
        mx = np.array([s["graines_max"] for s in self.stats], float)
        mo = np.array([s["graines_moyenne"] for s in self.stats], float)
        haut = max(mx.max(), 1)
        for serie, col in ((mx, OR), (mo, BLEU)):
            pts = [(x + 6 + (w - 12) * i / (len(serie) - 1), y + h - 8 - (h - 30) * v / haut)
                   for i, v in enumerate(serie)]
            pygame.draw.lines(e, col, False, pts, 2)
        self.texte(f"{int(haut)}", x + w - 30, y + 18, GRIS, self.petite)

    def dessiner_cerveau(self, i, x, y, w, h):
        """Schéma du MLP de la créature i : entrées -> cachée -> sorties, avec activations en direct."""
        W1, b1, W2, b2 = decouper(self.genomes[i:i + 1])
        W1, W2 = W1[0], W2[0]
        n_in, n_h, n_out = W1.shape[0], W1.shape[1], W2.shape[1]
        cols = [x + 40, x + w // 2, x + w - 50]

        def ys(n):
            return [y + 10 + (h - 20) * (k + 0.5) / n for k in range(n)]

        y_in, y_h, y_out = ys(n_in), ys(n_h), ys(n_out)
        e = self.ecran
        for a in range(n_in):
            for b in range(n_h):
                wgt = W1[a, b]
                if abs(wgt) > 0.25:
                    col = BLEU if wgt > 0 else ROUGE
                    pygame.draw.line(e, col, (cols[0], y_in[a]), (cols[1], y_h[b]), max(1, int(abs(wgt) * 2)))
        for b in range(n_h):
            for c in range(n_out):
                wgt = W2[b, c]
                col = BLEU if wgt > 0 else ROUGE
                pygame.draw.line(e, col, (cols[1], y_h[b]), (cols[2], y_out[c]), max(1, int(abs(wgt) * 2)))

        noms_in = [f"G{k + 1}" for k in range(C.NB_RAYONS)] + [f"O{k + 1}" for k in range(C.NB_RAYONS)] + ["E"]
        for a in range(n_in):
            v = self.X[i, a]
            pygame.draw.circle(e, couleur_activation(v), (cols[0], int(y_in[a])), 8)
            self.texte(noms_in[a], x, int(y_in[a]) - 7, GRIS, self.petite)
        for b in range(n_h):
            pygame.draw.circle(e, couleur_activation(self.cachee[i, b]), (cols[1], int(y_h[b])), 9)
        noms_out = ["rotation", "vitesse"]
        for c in range(n_out):
            v = self.actions[i, c]
            pygame.draw.circle(e, couleur_activation(v), (cols[2], int(y_out[c])), 11)
            self.texte(f"{noms_out[c]}", cols[2] - 20, int(y_out[c]) + 14, TEXTE, self.petite)
            self.texte(f"{v:+.2f}", cols[2] - 20, int(y_out[c]) + 28, OR, self.petite)

    # ------------------------------------------------------------ boucle principale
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
                        self.mode_rayons = (self.mode_rayons + 1) % 3
                    elif ev.key == pygame.K_s:
                        self.sauvegarder()
                if ev.type == pygame.MOUSEBUTTONDOWN and ev.pos[0] < C.LARGEUR:
                    d = np.linalg.norm(self.monde.pos - np.array(ev.pos), axis=1)
                    d[~self.monde.vivant] = np.inf
                    if d.min() < 30:
                        self.selection = int(np.argmin(d))

            if not self.pause:
                self.avancer(300 if self.turbo else VITESSES[self.i_vitesse])
            suivie = self.creature_suivie()
            self.dessiner_monde(suivie)
            self.dessiner_panneau(suivie)
            pygame.display.flip()
            self.horloge.tick(60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--charger", help="fichier .npz contenant une population (clé 'genomes')")
    args = ap.parse_args()
    genomes = np.load(args.charger)["genomes"] if args.charger else None
    App(genomes).boucle()


if __name__ == "__main__":
    main()

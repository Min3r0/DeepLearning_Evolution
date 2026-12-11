---
title: Écosystème - Étape 2 - Proies et prédateurs
aliases: [Étape 2 écosystème, Proies et prédateurs, eco2]
tags: [projet, ecosysteme, neuroevolution, coevolution, lotka-volterra, mlp, numpy, pygame]
type: projet-etape
projet: "[Projet Écosystème - MOC](projet-ecosysteme-moc.md)"
créé: 2026-10-27
statut: terminé
---

# 🦊 Étape 2 — Proies, prédateurs et évolution continue

> [!NOTE]
> **En une phrase**
> Deux espèces vivent ensemble dans l'arène. Les **proies** mangent des graines et les **prédateurs** mangent les proies. Il n'y a **plus de générations** : chaque créature naît, mange, **se reproduit quand elle a assez d'énergie** (son enfant est une copie mutée de son cerveau) et meurt. Sans aucune fonction de score, en 60 000 pas, les proies apprennent à **fuir** (réflexe de fuite de +0,16 à −0,64) et les prédateurs à **poursuivre** (de −0,08 à +0,40). Les populations finissent par **osciller** comme le prédit le modèle de [Lotka-Volterra](lotka-volterra.md).

**Projet :** [Projet Écosystème - MOC](projet-ecosysteme-moc.md) · **Étape précédente :** [Écosystème - Étape 1 - Neuroévolution](etape1-neuroevolution.md) · **Concepts :** [Lotka-Volterra](lotka-volterra.md), [Co-évolution](co-evolution.md), [Neuroévolution](neuroevolution.md)

![eco2_visualiseur](assets/eco2_visualiseur.png)
*Le visualiseur à t = 62 100 (état final de la simulation de référence, rechargé puis prolongé de 2 100 pas) : proies en jaune, prédateurs en rouge, graines en vert. À droite : populations en direct, diagramme de phase et cerveau de la créature suivie.*

---

## 1. Ce qui change par rapport à l'étape 1

| | Étape 1 | Étape 2 |
|---|---|---|
| Espèces | une seule | **proies + prédateurs** |
| Évolution | générations synchronisées, algorithme génétique explicite | **continue** : on se reproduit quand on a assez d'énergie |
| Fitness | `graines + 0,5 × survie`, calculée à la main | **implicite** : est « bon » ce qui laisse des descendants |
| Sélection | élitisme + tournoi + croisement | **aucune** règle : manger, survivre et se reproduire suffisent |
| Reproduction | sexuée (croisement uniforme) | **asexuée** : enfant = copie du parent + mutations |
| Taille de la population | fixe (60) | **variable** : elle dépend de la nourriture et des prédateurs |
| Nourriture | 70 graines qui repoussent aussitôt | **prairie à production fixe** : 0,75 graine par pas, au plus 150 au sol |

> [!NOTE]
> **Pourquoi une prairie à production fixe ? (choix du 2026-10-27)**
> Les premiers essais gardaient la repousse instantanée de l'étape 1. La nourriture n'était alors **jamais** limitée : les proies se multipliaient jusqu'au maximum autorisé par la taille des tableaux, et l'écosystème alternait entre saturation et effondrement. Deux solutions étaient possibles : un plafond de population artificiel, ou une prairie qui produit un nombre fixe de graines. Le choix s'est porté sur la **prairie**. C'est le modèle écologique classique : la nourriture fixe une **capacité de charge** (voir [Lotka-Volterra](lotka-volterra.md), § 3).

---

## 2. Les deux espèces

Les réglages sont inspirés de la nature. Une proie a les yeux sur les côtés : elle voit large mais pas loin. Un prédateur a les yeux de face : il voit loin mais étroit. Tous les réglages sont dans `config.py`.

| Réglage | Proie | Prédateur | Effet |
|---|---|---|---|
| Rayons de vision | 9 sur **240°**, portée 160 | 7 sur **80°**, portée 260 | les proies voient arriver le danger de côté ; les prédateurs repèrent de loin |
| Ce qu'elle voit (par rayon) | graine, obstacle, **prédateur** | **proie**, obstacle | |
| Entrées du cerveau | 9 × 3 + 1 = **28** | 7 × 2 + 1 = **15** | (+1 = énergie) |
| Cerveau | MLP 28 → 12 → 2 = **374 poids** | MLP 15 → 12 → 2 = **218 poids** | même architecture qu'à l'étape 1 |
| Vitesse max / rotation max | 3,0 / 0,30 rad | **3,4** / **0,13** rad | le prédateur est plus rapide en ligne droite, la proie plus agile |
| Taille | rayon 8 | rayon 11 | |
| Repas | graine : +0,40 d'énergie | proie : +1,0 d'énergie, puis **120 pas de digestion** | la digestion empêche un prédateur de vider un troupeau d'un coup |
| Coût de la vie | 0,0015 + 0,0015 × vitesse | 0,0030 + 0,0020 × vitesse | un prédateur affamé meurt plus vite |
| Reproduction | énergie ≥ 1,6, âge ≥ 150 | énergie ≥ 2,4, âge ≥ 300 | l'enfant reçoit 0,8 (proie) ou 1,2 (prédateur) d'énergie, prise au parent |
| Âge maximal | 3 000 pas ± 20 % | 4 500 pas ± 20 % | le renouvellement est indispensable à l'évolution |
| Population de départ / maximale | 60 / 160 | 8 / 60 | |

Les **prédateurs n'arrivent qu'à t = 2 000**. Les proies ont ainsi le temps d'apprendre à se nourrir. Sans ce délai, des prédateurs aléatoires dévoraient des proies naïves en quelques centaines de pas.

### Capacité de charge : combien de proies la prairie peut-elle nourrir ?
La prairie fournit $0{,}75 \times 0{,}40 = 0{,}30$ unité d'énergie par pas. Une proie qui avance à mi-vitesse dépense $0{,}0015 + 0{,}0015 \times 0{,}5 \approx 0{,}0023$ par pas. La prairie peut donc nourrir au plus $0{,}30 / 0{,}0023 \approx$ **130 proies**. À pleine vitesse, ce chiffre tombe à environ **100**. On observe effectivement un pic à 153 proies (t = 1 150), alimenté par les 100 graines du départ, puis une redescente vers cette limite.

---

## 3. Le cycle de vie (`monde.py → Ecosysteme.pas()`)

```mermaid
flowchart TD
    A["La prairie pousse<br/>0,75 graine / pas"] --> B["Perception<br/>rayons → 28 ou 15 entrées"]
    B --> C["Décision<br/>MLP → rotation, vitesse"]
    C --> D["Mouvement<br/>collisions, dépense d'énergie, vieillissement"]
    D --> E["Repas<br/>proies ← graines · prédateurs ← proies"]
    E --> F["Morts<br/>faim · vieillesse · prédation"]
    F --> G["Naissances<br/>énergie ≥ seuil et âge ≥ maturité<br/>→ enfant = copie mutée"]
    G --> H["Immigration de secours<br/>si une espèce < n_min"]
    H --> A
```

### La sélection naturelle, sans fonction de score
Il n'y a nulle part de `fitness` ni de `nouvelle_generation()`. Un cerveau qui mange bien atteint plus souvent le seuil de reproduction, donc il fait **plus d'enfants**. Ses enfants héritent de ses poids, avec environ 10 % des poids modifiés par un bruit $\mathcal{N}(0;\ 0{,}2^2)$. Un cerveau qui fuit mal se fait manger **avant** de se reproduire. La sélection est **implicite** : c'est la démographie qui fait le tri.

### Le filet de sécurité : l'immigration
Si une espèce tombe sous son minimum (8 proies ou 3 prédateurs), on ajoute des **copies mutées de survivants**. Cela évite qu'une extinction par malchance arrête l'expérience. C'est une intervention extérieure, donc on la **compte** : dans la simulation de référence, il y a eu **20 proies immigrées** (en 4 épisodes, tous après t = 30 000) et **0 prédateur** immigré. C'est très peu comparé aux **8 215 naissances** naturelles de proies.

---

## 4. Le code, fichier par fichier

| Fichier | Lignes (non vides) | Contenu |
|---------|-------:|---------|
| `config.py` | 77 | prairie, réglages des deux espèces, mutation, arrivée des prédateurs |
| `cerveau.py` | 39 | MLP vectorisé, avec les dimensions en paramètres, et `muter()` |
| `monde.py` | 312 | `Espece` (perception, mouvement, morts, reproduction, immigration) et `Ecosysteme` (prairie, repas, prédation, sauvegarde / reprise) |
| `mesures.py` | 49 | réflexes calculés directement sur les cerveaux (attirance, fuite, poursuite, vitesse) |
| `main.py` | 245 | **visualiseur pygame** : monde, rayons, champs de vision, courbes en direct, diagramme de phase, cerveau |
| `simulation_longue.py` | 75 | simulation sans affichage : `stats.csv`, fossiles tous les 10 000 pas, état final, film |
| `duels.py` | 82 | duels entre époques (course aux armements) |
| `figures.py` | 134 | figures de cette note |

### Lancer (Windows)

```powershell
cd DeepLearning_Evolution          # racine du dépôt cloné
.venv\Scripts\activate
pip install -r requirements.txt
cd projet_ecosysteme\etape2_predateurs

python main.py                                   # nouvel écosystème (arrivée des prédateurs à t = 2 000)
python main.py --charger resultats\etat_final.npz   # reprendre l'écosystème de référence après 60 000 pas
python simulation_longue.py --pas 60000          # simulation de référence (≈ 5 min, sans affichage)
python figures.py                                # regénère les figures dans ..\..\docs\assets
python duels.py                                  # duels entre époques (≈ 25 min)
```

| Touche | Effet |
|---|---|
| `ESPACE` | pause |
| `+` / `-` | vitesse de simulation |
| `T` | turbo (200 pas par image) |
| `R` | rayons de la créature suivie |
| `V` | champs de vision de tous les prédateurs |
| clic | suivre une proie ou un prédateur |
| `S` | sauvegarder l'état (`resultats_visuel/etat.npz`) |

La couleur d'une créature est plus vive quand elle est proche de son seuil de reproduction. Par défaut, on suit la proie qui a fait le plus d'enfants.

---

## 5. Résultats de la simulation de référence

Lancée le 2026-10-27 avec `python simulation_longue.py --pas 60000` (graine 42). Elle a duré **265 s** sur CPU.

| Indicateur | Proies | Prédateurs |
|---|---|---|
| Naissances | 8 215 | 1 053 |
| Morts de faim | 1 247 | 977 |
| Morts mangées | **6 992** (85 % des morts) | — |
| Morts de vieillesse | 19 | 48 |
| Immigrants de secours | 20 | 0 |
| Génération moyenne à t = 60 000 | **136,7** (max 145) | **55,0** (max 59) |
| Population entre 3 000 et 60 000 (moy. / min / max) | 57,5 / 8 / 121 | 27,6 / 4 / 49 |

### Dynamique des populations
![eco2_populations](assets/eco2_populations.png)

1. **t = 0 → 2 000, l'abondance.** Les proies sont seules et passent de 60 à 153 individus. La prairie se vide (jusqu'à 43 graines).
2. **t = 2 000 → 30 000, la coexistence calme.** Les 8 prédateurs se multiplient jusqu'à environ 30. Les proies redescendent vers 65 en moyenne. Les populations fluctuent **modérément** : la variabilité (écart-type / moyenne) est de 0,24 pour les proies et de 0,20 pour les prédateurs. Aucune immigration n'est nécessaire.
3. **t ≈ 30 000 → 60 000, les grandes oscillations.** Le régime change : des cycles amples apparaissent, avec des proies qui passent de 8 à 121, et la variabilité **double** (0,53 et 0,43). À chaque cycle, les proies explosent, puis les prédateurs, puis les proies s'effondrent, puis les prédateurs meurent de faim. La prairie se remplit (150 graines) quand les proies sont rares, et se vide quand elles abondent. Les 4 épisodes d'immigration tombent tous dans cette phase, au fond des creux.
4. **Les prédateurs suivent les proies avec un retard d'environ 1 000 pas** : c'est le pic de la corrélation croisée (0,48). C'est la signature de Lotka-Volterra.

![eco2_phase](assets/eco2_phase.png)
*Le diagramme de phase tourne bien dans le sens **anti-horaire**, comme le prédit Lotka-Volterra (aire signée positive sur les deux périodes). Après 30 000 pas, les boucles sont beaucoup plus larges.*

### Ce que les cerveaux ont appris
![eco2_reflexes](assets/eco2_reflexes.png)

Les mesures sont faites tous les 500 pas sur **toute la population vivante** (`mesures.py`). On montre au cerveau un seul objet sur un seul rayon et on lit sa réponse, comme pour `eco1_reflexes` à l'étape 1.

| t (pas) | Attirance graine (proies) | **Fuite** (proies) | Vitesse proies | **Poursuite** (prédateurs) | Vitesse prédateurs |
|---|---|---|---|---|---|
| 2 500 | 0,13 | +0,20 | 0,50 | −0,08 | 0,52 |
| 10 000 | 0,21 | −0,13 | 0,63 | −0,15 | 0,50 |
| 20 000 | 0,36 | −0,20 | 0,57 | −0,01 | 0,49 |
| 30 000 | 0,33 | −0,26 | 0,78 | +0,11 | 0,67 |
| 40 000 | **0,50** | **−0,68** | 0,94 | +0,21 | 0,78 |
| 50 000 | 0,31 | −0,62 | 0,97 | **+0,40** | 0,77 |
| 60 000 | 0,24 | −0,64 | 0,95 | +0,40 | 0,80 |

Rappel : −1 signifie que la créature se détourne toujours de l'objet, +1 qu'elle se tourne toujours vers lui.

- **Les proies apprennent d'abord à fuir.** Au départ, la corrélation de fuite est *positive* (+0,20) : des proies naïves se tournent **vers** les prédateurs, ce qui est un hasard de l'initialisation. Elle devient négative vers t = 8 000, stagne autour de −0,2 / −0,3, puis **plonge** brutalement à −0,68 entre 38 000 et 40 000. Au même moment, la vitesse de base des proies passe de 0,6 à 0,95 : les proies deviennent des fuyardes rapides.
- **Les prédateurs progressent plus lentement**, avec environ 2,5 fois moins de générations (55 contre 137). La poursuite est d'abord légèrement *négative* (jusqu'à −0,22 à t = 7 500), reste autour de 0 de 12 500 à 22 500, puis monte régulièrement à partir de 25 000 jusqu'à +0,40. Leur vitesse passe de 0,5 à 0,8.
- **L'accélération à la vue de l'autre espèce reste presque nulle** (moins de 0,06 en valeur absolue). L'évolution a préféré « toujours courir » plutôt que « courir seulement en cas de danger ». Il n'y a pas de coût caché qui rendrait l'économie d'énergie rentable.
- **L'attirance vers les graines baisse après t = 40 000** (de 0,50 à 0,24). Une hypothèse, non vérifiée : quand fuir devient vital, les poids du cerveau sont « recrutés » pour la fuite au détriment de la recherche de nourriture, car le réseau n'a que 12 neurones cachés.

> [!NOTE]
> **Pourquoi les grandes oscillations n'apparaissent qu'après 30 000 pas ?**
> Elles arrivent **en même temps** que l'accélération des deux espèces (vitesses de 0,6 à 0,95 pour les proies et de 0,5 à 0,8 pour les prédateurs) et que la montée de la poursuite. Interprétation proposée : des prédateurs plus efficaces correspondent à un coefficient $\beta$ plus grand dans Lotka-Volterra. Ils déciment les proies plus vite, puis meurent de faim plus vite : le système **amplifie** ses cycles. L'évolution a donc **changé la dynamique de l'écosystème lui-même**. Il ne s'agit que d'une seule simulation : il faudrait répéter avec d'autres graines aléatoires pour le confirmer.

### Générations et diversité
![eco2_generations](assets/eco2_generations.png)

- Les proies enchaînent **2,5 fois plus de générations** que les prédateurs : elles vivent moins longtemps et se reproduisent plus tôt. Elles **évoluent donc plus vite**, ce qui explique peut-être qu'elles « gagnent » d'abord la course (fuite apprise avant la poursuite).
- **Toutes les lignées sauf une disparaissent.** À t = 10 350, toutes les proies vivantes descendent d'**un seul** des 60 fondateurs. C'est le cas pour les prédateurs à t = 14 050 (1 fondateur sur 8). C'est la **dérive génétique** combinée à la sélection : la diversité ne vient plus ensuite que des mutations.

### Animation (3 000 derniers pas)
![eco2_film](assets/eco2_film.gif)

---

## 6. La course aux armements : duels entre époques

**Le problème.** Dans l'écosystème, on compare toujours des proies d'aujourd'hui à des prédateurs d'aujourd'hui. Si les deux camps progressent au même rythme, rien ne bouge en apparence : c'est la [Reine Rouge](co-evolution.md).

**La méthode** (`duels.py`) :
1. Pendant la simulation, l'état complet est sauvegardé tous les 10 000 pas (`resultats/fossiles/`).
2. On fait ensuite s'affronter 30 proies d'une époque contre 6 prédateurs d'une autre époque. L'arène est neutre : pas de reproduction, pas d'immigration, et 1 500 pas de duel.
3. On compte le pourcentage de proies mangées. Chaque case est la moyenne de 3 duels, soit 90 proies ; il faut compter environ ±10 points de bruit.

![eco2_duels](assets/eco2_duels.png)

| | Moyenne de la ligne ou de la colonne |
|---|---|
| **Prédateurs** de 10k → 20k → 30k → 40k → 50k → 60k (moyenne sur toutes les époques de proies) | 32 → 37 → **69** → 72 → 82 → **87 %** de proies mangées |
| **Proies** de 10k → … → 60k (moyenne sur toutes les époques de prédateurs) | **75** → 72 → 64 → 62 → 51 → **52 %** de proies mangées |
| **Diagonale** (même époque) | 50 → 43 → 80 → 76 → 73 → 87 % |

### Lecture
- **Les prédateurs progressent réellement.** À proies égales, un prédateur de t = 60 000 en mange **2,7 fois plus** qu'un prédateur de t = 10 000 (87 % contre 32 %). Le **grand saut a lieu entre 20 000 et 30 000** (37 → 69 %). C'est exactement la période où leur vitesse passe de 0,5 à 0,67 et où la poursuite devient positive (§ 5).
- **Les proies progressent réellement aussi.** À prédateurs égaux, les proies de t = 60 000 se font moins manger que celles de t = 10 000 (52 % contre 75 %). Face aux vieux prédateurs de 10k, seules 19 % se font prendre, contre 50 % pour leurs ancêtres de 10k.
- **La Reine Rouge.** Sur la diagonale, chaque camp face à son adversaire contemporain, le taux ne diminue **pas** malgré les progrès des proies. Il **augmente** même (50 → 87 %). Dans ce face-à-face, les prédateurs ont gagné la course. Pourtant, ils ne gagnent pas dans l'écosystème, parce que la **démographie compense** : quand les prédateurs mangent trop bien, les proies s'effondrent, puis les prédateurs meurent de faim. C'est le lien avec les grandes oscillations qui apparaissent après t = 30 000.

> [!TIP]
> **Bilan**
> Les duels confirment une **course aux armements** : chaque espèce bat ses ancêtres face à un même adversaire. Le succès « en direct » ne reflète pas ces progrès, car l'adversaire progresse en même temps.

---

## 7. Lien avec le cours

| Notion du cours | Où on la voit ici |
|---|---|
| [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md) | deux MLP de tailles différentes (28 → 12 → 2 et 15 → 12 → 2) |
| Fonction objectif | **disparue** : la reproduction différentielle la remplace. On n'optimise rien explicitement, pourtant des comportements optimisés émergent |
| Non-stationnarité | la « bonne » stratégie d'une proie dépend des prédateurs du moment, qui changent : l'objectif bouge pendant l'apprentissage. C'est le grand problème des GAN et de l'apprentissage multi-agents |
| Capacité du réseau | piste de la baisse d'attirance vers les graines quand la fuite devient vitale (12 neurones cachés à partager) |
| [Co-évolution](co-evolution.md) | duels entre époques (section 6) : chaque espèce bat ses ancêtres |

---

## 8. Expériences à tenter
- [ ] **Sans délai d'arrivée** (`INTRODUCTION_PREDATEURS = 0`) : les proies survivent-elles au premier contact ?
- [ ] **`PRODUCTION_GRAINES = 0.5`, puis `1.0`** : la capacité de charge change-t-elle l'amplitude des cycles ? Les prédateurs ont un temps de digestion, ce qui correspond à une réponse fonctionnelle de Holling de type II. Avec ce type de prédateurs, la théorie prédit des oscillations plus fortes quand $K$ augmente : c'est le « paradoxe de l'enrichissement » (Rosenzweig, 1971).
- [ ] **`digestion = 0`** pour les prédateurs : la surchasse fait-elle s'effondrer l'écosystème ?
- [ ] **Même vision pour tous** (240° pour les prédateurs) : la poursuite s'améliore-t-elle ?
- [ ] **Relancer avec `GRAINE_ALEATOIRE = 1, 2, 3`** : le passage aux grandes oscillations vers t = 30 000 se reproduit-il ?
- [ ] **Charger `etat_final.npz` et retirer les prédateurs** : les proies, devenues des fuyardes rapides, gardent-elles ce comportement ou le perdent-elles ?

## 9. Limites
- **Une seule simulation de référence** : toutes les interprétations (régime oscillant, recrutement des neurones) sont à confirmer avec plusieurs graines aléatoires.
- **Reproduction asexuée** : pas de croisement, donc les bonnes innovations de deux lignées ne peuvent pas se combiner. Ça peut accélérer la perte de diversité.
- **L'immigration de secours** est une intervention extérieure. Elle reste rare (20 individus contre 8 215 naissances), mais elle a probablement évité 4 extinctions des proies.
- **Pas de mémoire** : une proie qui perd un prédateur de vue « l'oublie » immédiatement. Ce sera le sujet de l'étape 5 (*RNN*).

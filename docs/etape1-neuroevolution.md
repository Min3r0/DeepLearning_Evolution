---
title: Écosystème - Étape 1 - Neuroévolution
aliases: [Étape 1 écosystème, Neuroévolution créatures, eco1]
tags: [projet, ecosysteme, neuroevolution, mlp, algorithme-genetique, numpy, pygame]
type: projet-etape
projet: "[Projet Écosystème - MOC](projet-ecosysteme-moc.md)"
créé: 2026-10-27
statut: terminé
---

# 🧬 Étape 1 — Créatures à cerveau MLP et neuroévolution

> [!NOTE]
> **En une phrase**
> 60 créatures se déplacent dans une arène. Chacune a un petit **réseau de neurones** ([Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md)) qui transforme ce qu'elle voit en mouvements. Au départ, les poids sont **aléatoires**. Après chaque génération, on garde les cerveaux qui ont **mangé le plus**, on les mélange et on les mute. Résultat : **sans aucun gradient**, la population passe de **5,7 à 34 graines** mangées en moyenne en 60 générations.

**Projet :** [Projet Écosystème - MOC](projet-ecosysteme-moc.md) · **Concept clé :** [Neuroévolution](neuroevolution.md) · **Étape suivante :** proies vs prédateurs.

![eco1_visualiseur](assets/eco1_visualiseur.png)
*Le visualiseur pygame après 60 générations. À gauche, le monde : rayons verts = graine vue, rayon rouge = obstacle vu. À droite, le cerveau de la créature sélectionnée, avec ses activations en direct.*

---

## 1. Ce que cette étape t'apprend

| Notion | Où on la voit dans le projet |
|--------|------------------------------|
| **Propagation avant** d'un MLP | `cerveau.py → propagation_avant()` : perceptions → couche cachée → actions, 60 fois par pas de temps |
| **Fonctions d'activation** ([Fonction d'activation](fonction-activation.md)) | `tanh` sur la couche cachée et sur la rotation (sortie dans [−1, 1]), `sigmoïde` sur la vitesse (sortie dans [0, 1]) |
| **Poids = paramètres = génome** | les 218 poids d'un cerveau, mis à plat dans un vecteur, que l'on mute et que l'on croise |
| **Calcul vectorisé sur un batch** | toute la population est calculée en une seule opération `einsum` : même idée que les batchs d'un [Tensor (PyTorch)](tensor-pytorch.md) |
| **Optimisation sans gradient** | l'algorithme génétique (`evolution.py`) remplace la [Rétropropagation](retropropagation.md) |
| **Fonction objectif** (fitness) | l'équivalent « à maximiser » d'une [Fonction de perte](fonction-perte.md) |
| **Comportement émergent** | se tourner vers la graine, contourner les rochers : rien de tout ça n'est programmé |

---

## 2. Le monde : règles du jeu

Tous les réglages sont dans `config.py`.

| Élément | Valeur | Rôle |
|---------|--------|------|
| Arène | 800 × 800, murs infranchissables | le terrain |
| Rochers | 3 cercles (rayons 55, 70, 60) | obstacles qui cachent les graines et bloquent le passage |
| Graines | 70 en permanence, rayon 6 | une graine mangée réapparaît ailleurs au hasard |
| Créatures | 60, rayon 9 | la population |
| Vitesse max | 3 unités / pas | |
| Rotation max | 0,25 rad / pas (≈ 14°) | |
| Énergie | départ 1,0 · max 2,0 · +0,45 par graine | |
| Métabolisme | −0,0015 / pas (même immobile) − 0,0015 × vitesse | bouger coûte, ne rien faire aussi |
| Génération | 1 200 pas max | ensuite, on passe à la reproduction |

> [!TIP]
> **Ordres de grandeur utiles**
> - À pleine vitesse, une créature dépense 0,003 / pas. Avec son énergie de départ, elle tient donc **≈ 333 pas** sans manger (≈ 667 pas si elle reste immobile).
> - Pour survivre 1 200 pas à pleine vitesse, il faut manger environ $(1200 \times 0{,}003 - 1) / 0{,}45 \approx$ **6 graines**.
> - À la génération 0, la population mange **5,7 graines en moyenne**, juste sous ce seuil. Cela explique que seules 37 créatures sur 60 survivent.

Une créature meurt quand son énergie tombe à 0 : elle s'immobilise (point gris) et ne mange plus.

---

## 3. Les capteurs : comment une créature « voit »

Chaque créature lance **7 rayons** répartis sur un champ de vision de 120° (de −60° à +60° autour de son regard), d'une portée de 180.

Pour chaque rayon, on mesure deux choses :
- la **proximité de la graine** la plus proche touchée : $p = 1 - d/180$ (1 = collée, 0 = rien en vue) ;
- la **proximité de l'obstacle** le plus proche (rocher ou mur).

On ajoute l'**énergie** normalisée ($E / E_{max}$), ce qui fait $7 \times 2 + 1 =$ **15 entrées**.

> [!NOTE]
> **Occlusion**
> Une graine située derrière un rocher n'est **pas** vue : sa proximité est mise à 0 si l'obstacle est plus proche qu'elle sur le même rayon.

### Géométrie : intersection rayon–cercle
Pour un rayon d'origine $\mathbf{p}$ et de direction unitaire $\mathbf{d}$, et un cercle de centre $\mathbf{c}$ et de rayon $r$ :

$$
\mathbf{v} = \mathbf{c} - \mathbf{p}, \qquad t = \mathbf{v}\cdot\mathbf{d}, \qquad h^2 = \lVert\mathbf{v}\rVert^2 - t^2
$$

- $t$ est la position du projeté du centre sur le rayon, et $h$ la distance entre le centre et le rayon.
- Le rayon **touche** le cercle si $t > 0$ et $h^2 < r^2$.
- Le point d'entrée se trouve alors à la distance $d = t - \sqrt{r^2 - h^2}$.

Dans `monde.py → _intersection_cercles()`, ce calcul est fait **d'un coup** pour 60 créatures × 7 rayons × 70 graines (tableau de forme `(60, 7, 70)`), puis on prend le minimum sur l'axe des graines.

---

## 4. Le cerveau : un MLP 15 → 12 → 2

```mermaid
flowchart LR
    subgraph Entrées["15 entrées"]
        G["G1…G7<br/>proximité graine"]
        O["O1…O7<br/>proximité obstacle"]
        E["E<br/>énergie"]
    end
    H["12 neurones cachés<br/>tanh"]
    R["rotation<br/>tanh ∈ [−1, 1]"]
    V["vitesse<br/>sigmoïde ∈ [0, 1]"]
    G --> H
    O --> H
    E --> H
    H --> R
    H --> V
```

Pour chaque créature $n$ :

$$
\mathbf{h} = \tanh(\mathbf{x}\,W_1 + \mathbf{b}_1), \qquad
\text{rotation} = \tanh(\mathbf{h}\,W_2^{(1)} + b_2^{(1)}), \qquad
\text{vitesse} = \sigma(\mathbf{h}\,W_2^{(2)} + b_2^{(2)})
$$

À chaque pas, l'angle augmente de $\text{rotation} \times 0{,}25$ rad et la créature avance de $\text{vitesse} \times 3$.

### Nombre de paramètres = longueur du génome

| Bloc | Forme | Paramètres |
|------|-------|-----------|
| $W_1$ | 15 × 12 | 180 |
| $\mathbf{b}_1$ | 12 | 12 |
| $W_2$ | 12 × 2 | 24 |
| $\mathbf{b}_2$ | 2 | 2 |
| **Total** | | **218** |

Le **génome** est ce vecteur de 218 nombres. La fonction `decouper()` le transforme en matrices **sans copie** : ce sont des *vues* NumPy, l'équivalent de `view()` en PyTorch (voir [Tensor (PyTorch)](tensor-pytorch.md)).

### Astuce : toute la population en une opération
Les poids de toute la population sont empilés : `W1` a la forme `(60, 15, 12)`. La propagation avant s'écrit :

```python
z1 = np.einsum('ni,nih->nh', X, W1) + b1   # pour chaque créature n : X[n] @ W1[n]
```

C'est un **produit matriciel par batch**, comme `torch.bmm`. On calcule 60 réseaux différents en même temps.

**Initialisation** : $W \sim \mathcal{N}(0, 1/n_{\text{entrées}})$ (type Xavier), biais à 0. Elle évite que les `tanh` saturent dès le départ (voir [Fonction d'activation](fonction-activation.md)).

---

## 5. La boucle de vie d'une génération

```mermaid
flowchart TD
    A["Population de 60 génomes"] --> B["Nouveau monde<br/>(graines et positions aléatoires)"]
    B --> C["percevoir()<br/>7 rayons → 15 entrées"]
    C --> D["propagation_avant()<br/>MLP → rotation, vitesse"]
    D --> F["agir()<br/>déplacement, collisions,<br/>énergie, repas, morts"]
    F -->|"t < 1200 et au moins une vivante"| C
    F -->|"fin de génération"| G["fitness = graines + 0,5 × survie"]
    G --> H["nouvelle_generation()<br/>élitisme → tournoi → croisement → mutation"]
    H --> A
```

À chaque génération, le monde est **retiré au sort** (graines et positions de départ). Les créatures doivent donc apprendre une **stratégie générale**, pas un parcours par cœur.

---

## 6. L'algorithme génétique (`evolution.py`)

### Fitness (ce qu'on maximise)
$$
f = \text{graines mangées} + 0{,}5 \times \frac{\text{pas survécus}}{1200}
$$
Le bonus de survie vaut au plus 0,5, moins qu'une graine. Il ne sert qu'à **départager** les ex æquo : manger reste l'objectif principal.

### Passage de la génération $g$ à $g+1$

1. **Élitisme**. Les 10 % meilleurs (6 créatures) sont recopiés **tels quels**, ce qui garantit qu'on ne perd jamais le meilleur cerveau. Dans le visualiseur, ce sont les créatures avec un **anneau doré**.
2. **Sélection par tournoi** ($k = 3$). On tire 3 individus au hasard, et le meilleur devient parent. Les bons sont favorisés, sans écraser complètement la diversité.
3. **Croisement uniforme** (probabilité 0,7). Chaque poids de l'enfant vient au hasard du père ou de la mère. Sinon, l'enfant est un clone du parent.
4. **Mutation gaussienne**. Chaque poids a 10 % de chances de recevoir un bruit $\varepsilon \sim \mathcal{N}(0;\ 0{,}25^2)$, soit environ 22 poids modifiés par enfant.

> [!NOTE]
> **Pourquoi ça marche sans gradient ?**
> La sélection joue le rôle du gradient. Une mutation qui améliore le comportement augmente les chances de l'enfant d'être choisi comme parent, donc elle se **propage** dans la population. Une mutation néfaste disparaît. C'est une **recherche aléatoire guidée par la performance**. Elle est beaucoup moins efficace que la [Rétropropagation](retropropagation.md) pour de gros réseaux, mais elle n'a besoin ni d'une fonction dérivable ni d'une « bonne réponse » à imiter. Voir [Neuroévolution](neuroevolution.md).

---

## 7. Le code, fichier par fichier

| Fichier | Lignes (non vides) | Contenu |
|---------|-------:|---------|
| `config.py` | 42 | tous les paramètres commentés : c'est le seul fichier à modifier pour expérimenter |
| `monde.py` | 144 | classe `Monde` : positions, énergie, capteurs (`percevoir`), physique (`agir`), fitness |
| `cerveau.py` | 49 | génome ↔ matrices (`decouper`), initialisation, `propagation_avant` vectorisée |
| `evolution.py` | 40 | tournoi, croisement, mutation, `nouvelle_generation` |
| `simulation.py` | 37 | un `pas()` = percevoir → penser → agir ; évaluation d'une génération ; statistiques |
| `main.py` | 240 | **visualiseur pygame** : monde, rayons, courbe, cerveau en direct |
| `entrainement.py` | 50 | entraînement rapide sans affichage, avec sauvegarde des résultats |
| `figures.py` | 140 | génère les figures de cette note et `indicateurs_champions.csv` à partir des résultats |

### Lancer le projet (Windows)

```powershell
cd DeepLearning_Evolution          # racine du dépôt cloné
.venv\Scripts\activate
pip install -r requirements.txt
cd projet_ecosysteme\etape1_neuroevolution

python main.py                                           # regarder l'évolution depuis zéro
python main.py --charger resultats\population_finale.npz # regarder la population déjà entraînée
python entrainement.py --generations 60                  # entraînement rapide (~2 min), sans affichage
python figures.py --resultats resultats --assets ..\..\docs\assets   # regénérer les figures
```

> [!WARNING]
> **Installation de pygame sous Windows (incident du 2026-10-27)**
> `pip install pygame` a échoué : `ModuleNotFoundError: No module named 'setuptools._distutils.msvccompiler'`.
> **Cause** : pygame 2.6.1 ne fournit pas de paquet précompilé (*wheel*) pour la version récente de Python du `.venv`. pip essaie donc de le **compiler**, et cette compilation dépend de `distutils`, qui a été retiré des versions récentes de Python et de setuptools.
> **Solution** : installer **`pygame-ce`** (*Community Edition*), un fork maintenu qui a la même API (on écrit toujours `import pygame`) et des wheels pour les Python récents. Le fichier `requirements.txt` a été corrigé en conséquence.
> ```powershell
> pip install pygame-ce
> ```

**Commandes du visualiseur :**

| Touche | Effet |
|--------|-------|
| `ESPACE` | pause / reprise |
| `+` / `-` | accélérer / ralentir |
| `T` | turbo (calcule sans dessiner, pour enchaîner les générations) |
| `R` | rayons : créature sélectionnée / toutes / aucun |
| clic | sélectionner une créature (son cerveau s'affiche) |
| `S` | sauvegarder dans `resultats_visuel/` |

**Lire le schéma du cerveau** : un trait bleu est un poids positif, un trait rouge un poids négatif, et l'épaisseur donne $|w|$. Pour $W_1$, seuls les poids avec $|w| > 0{,}25$ sont tracés. La couleur d'un neurone donne son activation, de −1 (rouge) à +1 (bleu).

---

## 8. Résultats de l'entraînement de référence

Entraînement lancé le 2026-10-27 avec `python entrainement.py --generations 60` (graine 42). Il a duré environ 100 s sur CPU. Les fichiers sont dans `resultats/`.

![eco1_courbes](assets/eco1_courbes.png)

| Génération | Graines (meilleure) | Graines (moyenne) | Vivantes à la fin | Distance moyenne parcourue |
|-----------:|-------------------:|------------------:|------------------:|---------------------------:|
| 0 | 19 | 5,73 | 37 / 60 | 1 467 |
| 5 | 28 | 12,12 | 51 / 60 | 1 894 |
| 10 | 30 | 13,60 | 55 / 60 | 1 987 |
| 20 | 41 | 24,77 | 59 / 60 | 2 798 |
| 30 | 50 | 30,48 | 58 / 60 | 3 090 |
| 40 | 57 | 32,65 | 60 / 60 | 3 462 |
| 59 | 58 | 34,22 | 60 / 60 | 3 521 |

La distance maximale possible est $3 \times 1200 = 3600$.

### Mesurer le cerveau lui-même
Pour comprendre **ce qui change dans le cerveau**, on mesure deux indicateurs sur le champion de chaque génération, sans simulation (`figures.py → indicateurs_cerveau()`) :
- **réflexe d'orientation** : on place une graine sur chaque rayon, de −60° à +60°, et on calcule la corrélation entre l'angle de la graine et la rotation produite. +1 signifie que le champion tourne toujours du côté de la graine ; 0 signifie qu'il n'y a aucun lien.
- **vitesse demandée** : la sortie « vitesse » moyenne dans ces mêmes situations.

![eco1_maturation](assets/eco1_maturation.png)

| Génération | 0 | 5 | 10 | 15 | 20 | 25 | 30 | 40 | 59 |
|---|---|---|---|---|---|---|---|---|---|
| Réflexe | 0,37 | 0,60 | 0,17 | 0,47 | 0,62 | 0,85 | 0,84 | 0,96 | 0,96 |
| Vitesse | 0,50 | 0,47 | 0,56 | 0,69 | 0,80 | 0,84 | 0,91 | 0,97 | 0,95 |

*(Toutes les valeurs : `resultats/indicateurs_champions.csv`.)*

### Journal : ce qui s'est passé, phase par phase
1. **Génération 0, le chaos.** Les cerveaux sont aléatoires. Certaines créatures tournent en rond autour d'un rocher, d'autres longent un mur ou avancent en ligne droite. Elles mangent par **hasard** quand elles croisent une graine, et 23 créatures sur 60 meurent de faim. Le meilleur cerveau a un réflexe faible (0,37) et une vitesse moyenne (0,50).
2. **Générations 1 à 10, des essais instables.** La moyenne double (5,7 → 13,6) et la survie monte à 55/60. Pourtant le réflexe du champion **oscille fortement** (0,60 à la génération 5, −0,11 à la génération 8). Le monde étant tiré au sort, le champion d'une génération est parfois une créature simplement **chanceuse**. La population, elle, progresse quand même : c'est la moyenne qui compte, pas le champion.
3. **Générations 10 à 25, le décollage.** C'est la phase la plus rapide : la moyenne passe de 13,6 à environ 30. Deux traits se fixent **en même temps** : le réflexe d'orientation (> 0,8 dès la génération 21) et la vitesse (0,56 → 0,84). Les deux se renforcent mutuellement, car aller vite n'a d'intérêt que si on va vers les graines. À partir de la génération 19, il n'y a pratiquement plus aucune mort.
4. **Générations 25 à 60, le plateau.** Les gains ralentissent (moyenne de 30 à 34). Le réflexe se stabilise autour de 0,9–0,97 et la vitesse autour de 0,95. Le record est de **62 graines**, atteint à la génération 33. La courbe du maximum reste **bruitée** parce qu'un même cerveau fait mieux ou moins bien selon la disposition des graines.

> [!TIP]
> **Bilan chiffré**
> En 60 générations, la population mange **× 6** plus de graines (moyenne de 5,73 → 34,22), et la survie passe de 62 % à 100 %. Tout cela vient uniquement de la sélection, du croisement et de la mutation de 218 poids.

### Comportement : génération 0 vs génération finale
![eco1_trajectoires](assets/eco1_trajectoires.png)
*Mêmes conditions de départ (graine du monde = 7), trajectoires de 8 créatures sur les 500 premiers pas.*

- **À gauche** (génération 0) : des trajectoires **rectilignes ou circulaires**, sans rapport avec les graines. Au total, 362 graines ont été mangées.
- **À droite** (après évolution) : des trajectoires **sinueuses**, qui zigzaguent d'une graine à l'autre et **contournent les rochers**. Au total, 2 038 graines ont été mangées, soit × 5,6.

| Génération 0 | Génération finale |
|:-:|:-:|
| ![eco1_gen0](assets/eco1_gen0.gif) | ![eco1_genfinale](assets/eco1_genfinale.gif) |

### Ce que le réseau a appris : le réflexe d'orientation
![eco1_reflexes](assets/eco1_reflexes.png)

**L'expérience.** On présente au cerveau une graine vue sur **un seul rayon** (proximité 0,6, énergie 0,5), puis on lit sa sortie « rotation ».

- **Champion de la génération 0 (gris)** : ses réponses sont faibles et incohérentes, sans lien avec la position de la graine.
- **Champion final (bleu)** :
  - graine à gauche (−60°, −40°, −20°) → rotation de −0,9 à −0,4, il **tourne à gauche** ;
  - graine en face (0°) → rotation ≈ 0, il **va tout droit** ;
  - graine à droite (+20° à +60°) → rotation ≈ +0,9, il **tourne à droite**.

C'est un **comportement de poursuite**, découvert sans qu'aucune règle ne soit écrite. On peut aussi noter que l'évolution a poussé la **vitesse presque au maximum** (sortie ≈ 0,95, distance parcourue ≈ 98 % du max). Avec ces coûts de mouvement, courir rapporte plus de graines que ce que ça coûte en énergie.

---

> [!NOTE]
> **Variante « nourriture rare » : testée puis annulée (2026-10-27)**
> Un délai et une distance de repousse des graines ont été ajoutés pour forcer les créatures à se déplacer, puis **retirés du code** (décision du 2026-10-27). Le code est revenu exactement à l'état de référence décrit dans cette note. Le détail des mesures et des conclusions est conservé dans *Historique du projet Deep Learning* :
> - le délai fixe une **capacité de charge**, et le nombre de survivantes se cale sur ce que le monde peut nourrir ;
> - la vitesse de capture des graines est 3 à 4,5 fois plus rapide après évolution ;
> - la distance de repousse à 300 n'a pas eu d'effet mesurable.

## 9. Lien avec le cours : évolution vs rétropropagation

| | Neuroévolution (étape 1) | Rétropropagation ([Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md)) |
|---|---|---|
| Signal utilisé | un score global par individu (fitness) | l'erreur sur chaque exemple |
| Besoin d'un gradient | ❌ | ✅ (fonction dérivable) |
| Besoin de « bonnes réponses » | ❌ : seulement un score | ✅ en supervisé |
| Coût | beaucoup d'évaluations (60 vies × 60 générations) | une passe avant + une passe arrière par batch |
| Passe à l'échelle | mal au-delà de quelques milliers de poids (hors variantes avancées) | des millions ou milliards de poids |
| Ici | ✅ idéal : 218 poids, récompense rare | sera utilisé à l'étape 3 (renforcement) |

---

## 10. Expériences à tenter (modifier `config.py`)

- [ ] **Supprimer la vision des graines** (mettre les entrées G à 0 dans `percevoir`) : la population peut-elle encore progresser ? Elle ne peut alors qu'apprendre à « balayer » l'arène.
- [ ] **`COUT_MOUVEMENT = 0.01`** : bouger devient cher. Est-ce que des stratégies plus lentes apparaissent ?
- [ ] **`NB_NOURRITURE = 20`** (famine) : la pression de sélection augmente. Est-ce que la survie devient le facteur principal ?
- [ ] **`FORCE_MUTATION = 1.0`**, puis **`0.02`** : on compare exploration et exploitation (une mutation trop forte casse les bons cerveaux, une trop faible fait stagner).
- [ ] **`TAUX_ELITE = 0`** : sans élitisme, la courbe du maximum devient-elle plus instable ?
- [ ] **`NB_CACHES = 2`**, puis **`NB_CACHES = 32`** : la taille du réseau limite-t-elle le comportement ?
- [ ] **`ROCHERS = []`** : sans obstacles, l'apprentissage est-il plus rapide ?
- [ ] Remplacer `tanh` par `ReLU` dans la couche cachée (voir [Fonction d'activation](fonction-activation.md)).

> [!NOTE]
> **Consigner chaque expérience**
> Pour chaque test : paramètre modifié, valeur, graines moyennes à la génération 30 et à la génération 60, et une observation du comportement. On l'ajoute ensuite dans *Historique du projet Deep Learning*.

---

## 11. Limites et pistes
- **Pas de reproduction « naturelle »** : les générations sont synchronisées, et tout le monde meurt et renaît en même temps. Une version plus réaliste ferait se reproduire une créature quand elle a assez d'énergie. Cette piste pourra être utilisée à l'étape 2.
- **Fitness bruitée** : un seul monde est évalué par génération. On pourrait faire la moyenne sur plusieurs mondes, ce qui coûte plus cher mais rend la sélection plus fiable.
- **Topologie fixe** : seuls les poids évoluent. NEAT fait aussi évoluer le nombre de neurones et les connexions (voir [Neuroévolution](neuroevolution.md)).
- **Pas de mémoire** : la créature réagit uniquement à l'instant présent. Une graine qui sort du champ de vision est « oubliée ». Ce sera le sujet de l'étape 5 (*RNN*).

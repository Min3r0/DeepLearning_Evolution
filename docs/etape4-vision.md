---
title: Écosystème - Étape 4 - Vision par pixels
aliases: [Étape 4 écosystème, Vision par pixels, eco4, CNN écosystème]
tags: [projet, ecosysteme, cnn, convolution, vision, apprentissage-par-renforcement, ppo, pytorch]
type: projet-etape
projet: "[Projet Écosystème - MOC](projet-ecosysteme-moc.md)"
créé: 2026-12-11
statut: terminé
---

# 👁️ Étape 4 — Vision par pixels (réseau convolutif)

> [!NOTE]
> **En une phrase**
> La proie ne reçoit plus 28 capteurs préparés à la main mais une **image** de 32 × 32 pixels du monde autour d'elle (3 canaux : graines, obstacles, prédateurs). Un **[réseau convolutif](cnn.md)** apprend seul à y repérer ce qui compte, avec le **même algorithme PPO** que l'[étape 3](etape3-renforcement.md). Sur les mêmes 50 épisodes de test, elle mange **27,0 graines** par épisode, contre **14,6** pour l'agent à capteurs de l'étape 3 et **24,5** pour un MLP qui reçoit les mêmes pixels.

**Projet :** [Projet Écosystème - MOC](projet-ecosysteme-moc.md) · **Étape précédente :** [Écosystème - Étape 3 - Apprentissage par renforcement](etape3-renforcement.md) · **Étape suivante :** [Écosystème - Étape 5 - Mémoire et saisons](etape5-memoire.md) · **Concepts :** [CNN](cnn.md), [Apprentissage par renforcement](apprentissage-renforcement.md), [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md), [Rétropropagation](retropropagation.md), [Tensor (PyTorch)](tensor-pytorch.md)
**Code :** [`projet_ecosysteme/etape4_vision/`](../projet_ecosysteme/etape4_vision) (PR #13)

![eco4_visualiseur](assets/eco4_visualiseur.png)
*Le visualiseur : la proie (jaune) et son champ de vision (carré violet, tourné avec elle). À droite : l'image qu'elle reçoit (haut = devant), les 16 cartes d'activation de la 1re convolution et la probabilité π(a | s) des 6 actions.*

---

## 1. Ce qui change par rapport à l'étape 3

| | Étape 3 | Étape 4 |
|---|---|---|
| Ce que reçoit la proie | 28 nombres : 9 rayons × [graine, obstacle, prédateur] + énergie | une **image 3 × 32 × 32** (3 072 pixels) + énergie |
| Qui a conçu la perception ? | nous (lancer de rayons, proximité 1 − d/portée) | le **réseau** l'apprend |
| Cerveau | MLP 28 → 64 → 64 → 6 (acteur) et → 1 (critique) | **CNN** à 3 convolutions + couche dense 128, partagé par l'acteur et le critique |
| Poids | 12 487 | **118 231** |
| Algorithme | PPO | **le même PPO**, sans une ligne de plus |
| Monde, prédateurs, actions, récompenses, épisodes de test | | **identiques** (graine 42, test graine 1 000) |

> [!NOTE]
> **Réutiliser l'étape 3 plutôt que la recopier**
> L'étape 4 ne contient **aucun nouvel algorithme d'apprentissage**. On a seulement ajouté deux paramètres facultatifs aux fonctions de l'étape 3 : `ppo.entrainer(..., classe_mondes=Mondes, fabrique_reseau=ActeurCritique)` et `evaluation.evaluer(..., classe_mondes=Mondes)`. Les valeurs par défaut redonnent exactement l'étape 3 : l'agent PPO de l'étape 3 refait **14,64** graines au test. PPO ne sait pas ce qu'est une image : il reçoit un vecteur d'observation et un réseau qui sait calculer `distribution(obs)` et `valeur(obs)`. C'est l'intérêt d'une interface commune, et c'est ainsi que DQN est passé des capteurs aux pixels d'Atari en 2013.

---

## 2. Les nouveaux yeux (`vision.py`)

![eco4_vue](assets/eco4_vue.png)
*À gauche, le monde autour de la proie ; le carré violet est la zone qu'elle voit. Ensuite, l'image reçue (en couleur), puis ses 3 canaux séparés. Le triangle jaune marque la position de la proie au centre de l'image.*

| Élément | Valeur | Pourquoi |
|---|---|---|
| Zone vue | carré de **320 × 320** unités centré sur la proie | 160 unités de chaque côté = la portée des rayons de l'étape 3 |
| Orientation | **égocentrique** : l'image tourne avec la proie, le haut est toujours devant | « graine en haut à gauche » veut toujours dire « tourner à gauche » |
| Résolution | 32 × 32 pixels, soit **10 unités par pixel** | une graine (12 unités de diamètre) occupe 1 à 2 pixels ; un prédateur 2 à 3 |
| Canaux | 0 = graines, 1 = obstacles (rochers et murs), 2 = prédateurs | comme les canaux R, V, B d'une photo |
| Intensité d'un pixel | $\text{clip}\left(1 - \dfrac{d_\text{bord}}{10},\ 0,\ 1\right)$ | 1 dans l'objet, 0 à plus d'un pixel du bord : **anticrénelage**, une graine entre deux pixels reste visible |
| Énergie | ajoutée **après** les convolutions, à côté des 800 caractéristiques | elle ne se « voit » pas |

**Comment l'image est calculée, sans moteur graphique :** on place une grille de 32 × 32 points autour de la proie, tournée selon son angle (`points_monde`). Pour chaque point, on calcule la distance au bord de la graine, du rocher et du prédateur les plus proches (`bord_disques`, avec l'astuce $|p-c|^2 = |p|^2 + |c|^2 - 2\,p\cdot c$, où $p\cdot c$ est un produit matriciel), puis on la transforme en intensité. Tout est vectorisé sur les 16 mondes : une image coûte environ 0,6 ms par monde, contre 0,02 ms pour les 28 capteurs.

> [!WARNING]
> **Ce que l'image donne de plus que les rayons**
> 1. Elle couvre **360°** : les rayons de l'étape 3 couvraient 240°, et la proie ne voyait pas derrière elle.
> 2. C'est une vue **de dessus** : les rochers ne cachent rien.
> 3. Elle montre **tous les objets** du carré. Un rayon ne donnait que l'objet le plus proche dans sa direction, et une graine entre deux rayons (espacés de 30°) était invisible.
>
> La comparaison « pixels contre capteurs » n'est donc pas qu'une affaire de réseau : elle porte aussi sur **la quantité d'information**. D'où les deux témoins du § 4.

---

## 3. Le cerveau convolutif (`reseaux_vision.py`)

```mermaid
flowchart LR
    O["Observation<br/>3 073 nombres"] --> R["Remise en forme<br/>image 3×32×32<br/>+ énergie"]
    R --> C1["Conv 4×4, pas 2<br/>16 filtres, ReLU<br/>16×15×15"]
    C1 --> C2["Conv 3×3, pas 2<br/>32 filtres, ReLU<br/>32×7×7"]
    C2 --> C3["Conv 3×3, pas 1<br/>32 filtres, ReLU<br/>32×5×5 = 800"]
    C3 --> D["Dense 801 → 128<br/>ReLU"]
    R -->|énergie| D
    D --> A["Acteur<br/>6 logits → π(a|s)"]
    D --> V["Critique<br/>1 valeur V(s)"]
```

- **Encodeur partagé** : l'acteur et le critique utilisent les mêmes convolutions (à l'étape 3, ils avaient chacun leur MLP). C'est l'usage avec des images : moins de calcul, et les deux têtes profitent des mêmes détecteurs.
- **Initialisation** : comme à l'étape 3, la dernière couche de l'acteur est quasi nulle, si bien que la politique de départ est uniforme (entropie ln 6 = 1,79).
- **Champ récepteur** : un neurone de la 3e couche voit 16 × 16 pixels, soit la moitié de l'image. La couche dense combine ensuite toutes les positions.
- Détail des 118 231 poids et rappel sur les convolutions : voir [CNN](cnn.md) § 3.1.

**Le témoin MLP** : pour mesurer ce qu'apportent les convolutions, on entraîne aussi l'`ActeurCritique` de l'étape 3 directement sur les 3 073 pixels aplatis (3 073 → 64 → 64 → 6, et un critique identique). Il a **402 247 poids**, 3,4 fois plus que le CNN, et aucun partage de poids.

---

## 4. Les expériences

Quatre agents PPO, avec les mêmes hyperparamètres que l'étape 3 (16 mondes, 2 000 000 de pas, γ = 0,99, λ = 0,95, clip 0,2, Adam 3·10⁻⁴) et la même graine 42 :

| Agent | Yeux | Cerveau | Durée d'entraînement (1 cœur CPU) | Script |
|---|---|---|---|---|
| PPO capteurs 240° | 9 rayons sur 240° (étape 3) | MLP | 255 s (étape 3) | `../etape3_renforcement/ppo.py` |
| **Témoin** PPO capteurs 360° | 9 rayons **tous les 40°** sur 360° | MLP | 277 s | `temoin_360.py` |
| **Témoin** PPO pixels MLP | image 32 × 32 | MLP 3 073 → 64 → 64 | 1 484 s (25 min) | `ppo_vision.py --reseau mlp` |
| **PPO pixels CNN** | image 32 × 32 | CNN | 2 937 s (49 min) | `ppo_vision.py` |

*Les entraînements tournaient en parallèle (un cœur chacun, sur 4) : les durées sont indicatives. Le rendu des images et les convolutions rendent l'entraînement 6 à 12 fois plus long qu'avec les capteurs.*

---

## 5. Résultats

Mêmes **50 épisodes de test** pour tous (mondes tirés avec la graine 1 000), action la plus probable (`evaluation_vision.py`) :

| Méthode | Graines / épisode | Survie (pas) | Mangée | Morte de faim | Survit 1 000 pas |
|---|---|---|---|---|---|
| Hasard | 1,2 ± 1,2 | 562 | 28 % | 68 % | 4 % |
| Neuroévolution (proies de l'étape 2) | 8,1 ± 5,0 | 696 | 50 % | 10 % | 40 % |
| PPO capteurs 240° (étape 3) | 14,6 ± 6,5 | 775 | 44 % | 0 % | 56 % |
| PPO capteurs 360° (témoin) | 14,4 ± 5,8 | 782 | 42 % | 0 % | 58 % |
| PPO pixels MLP (témoin) | 24,5 ± 6,8 | 903 | 24 % | 0 % | 76 % |
| **PPO pixels CNN** | **27,0** ± 7,3 | **910** | **22 %** | 0 % | **78 %** |

![eco4_comparaison](assets/eco4_comparaison.png)

![eco4_apprentissage](assets/eco4_apprentissage.png)
*Graines par épisode pendant l'entraînement (moyenne glissante sur 200 épisodes, avec le tirage aléatoire de PPO). Les deux agents « pixels » décollent plus vite que les agents à capteurs et plafonnent bien plus haut. Le CNN passe 20 graines vers 300 000 pas ; le MLP y arrive vers 450 000.*

### 5.1 Lecture
1. **Voir derrière soi n'explique pas le gain.** Les capteurs répartis sur 360° font 14,4, autant que sur 240° (14,6). Avec 9 rayons seulement, élargir le champ écarte les rayons (40° au lieu de 30°) et rate davantage de graines.
2. **C'est la richesse de l'image qui compte.** Même avec un simple MLP, les pixels font **+68 %** (24,5 contre 14,6) : l'image montre toutes les graines et les deux prédateurs à la fois, sans trou entre les rayons ni rocher qui masque.
3. **Les convolutions apportent un gain supplémentaire, plus modeste** : 27,0 contre 24,5 (+10 %), avec 3,4 fois moins de poids et une montée plus rapide. Épisode par épisode (mêmes mondes), l'écart vaut +2,5 ± 1,3 graines (environ 1,9 erreur-type) et le CNN fait mieux dans 31 épisodes sur 50 (moins bien dans 15) : l'avantage est probable, mais il repose sur un seul entraînement par méthode.
4. **La proie survit mieux** : elle n'est plus mangée que dans 22 % des épisodes (44 % à l'étape 3). Voir les prédateurs arriver de dos change tout… à condition d'avoir aussi une vue d'ensemble, puisque le témoin à 360° n'en profite pas (42 %).

### 5.2 Réflexes appris
Même idée qu'aux étapes précédentes : on place **un seul objet** dans une image vide, à 80 unités, dans une direction θ, et on lit la politique. La corrélation entre θ et la rotation moyenne choisie sous π, calculée dans le même champ de ±120° qu'à l'étape 3, vaut :

| Réflexe | Neuroévolution (étape 2) | PPO capteurs (étape 3) | PPO pixels MLP | **PPO pixels CNN** |
|---|---|---|---|---|
| Graine : attirance | +0,24 | +0,77 | +0,87 | **+0,90** |
| Prédateur : fuite | −0,64 | −0,83 | **−0,89** | −0,87 |

*(À l'étape 3, la corrélation était calculée sur l'action la plus probable ; ici, sur la rotation moyenne sous π. Les ordres de grandeur sont comparables, les décimales non.)*

![eco4_reflexes](assets/eco4_reflexes.png)
*Une graine à gauche → « vite ← », à droite → « vite → », en face → « vite ↑ ». Un prédateur à droite → « vite ← », à gauche → « vite → ». Le réflexe vaut aussi **derrière** la proie (de ±120° à ±180°), ce que les rayons de l'étape 3 ne permettaient pas.*

### 5.3 Dans la tête du CNN
![eco4_filtres](assets/eco4_filtres.png)
*Les 16 filtres de la 1re convolution. Plusieurs filtres sont de vrais **détecteurs** : f8 et f10 ont des poids positifs sur tout le canal « graines » (ils s'allument sur une graine) ; f0, f2, f5, f9 et f12 répondent au canal « prédateurs », et f1 y est fortement négatif. Les poids du canal « obstacles » sont faibles : les rochers comptent peu pour la décision, car la collision ne coûte rien (la proie glisse le long du rocher).*

![eco4_saillance](assets/eco4_saillance.png)
*Carte de saillance : la valeur absolue du gradient $\left|\partial \log \pi(a^* \mid s) / \partial\,\text{pixel}\right|$ montre quels pixels feraient changer la décision. Le CNN regarde surtout une zone de 5 à 8 pixels (50 à 80 unités) **devant et autour** de lui. Les graines lointaines pèsent peu : la proie a appris une stratégie locale (« la plus proche d'abord »), suffisante quand 40 graines repoussent sans cesse. La saillance se calcule par la même [Rétropropagation](retropropagation.md) que l'entraînement, mais en dérivant par rapport à l'**entrée** au lieu des poids.*

### 5.4 Courbes internes
- Entropie finale de la politique : 0,52 (CNN) et 0,62 (MLP), contre ≈ 0,5–0,6 à l'étape 3.
- Fraction des ratios « clippés » : ≈ 9 % à la fin, contre ≈ 4 % à l'étape 3. Avec plus de poids, une mise à jour déplace davantage la politique.
- Perte du critique : 0,15 (CNN) et 0,03 (MLP) à la dernière mise à jour.

---

## 6. Décisions (journal)

- **Vue égocentrique et centrée** plutôt qu'une carte globale fixe : le réseau n'a pas à apprendre à tourner les coordonnées, et la règle « graine à gauche, tourner à gauche » est la même partout. Centrée (et non placée en bas de l'image) pour couvrir aussi l'arrière.
- **32 × 32 pixels à 10 unités par pixel** : le plus petit réglage où une graine reste visible (anticrénelage) ; 64 × 64 aurait multiplié le coût par 4.
- **3 canaux séparés** plutôt qu'une image en couleurs mélangées : chaque type d'objet a son canal, et le réseau n'a pas à « démêler » les couleurs.
- **Observation plate** (3 073 nombres) plutôt qu'un tenseur image : le PPO et l'évaluation de l'étape 3 fonctionnent sans modification ; le réseau remet l'image en forme.
- **Un seul fil de calcul, graine 42** : un test vérifie que deux entraînements courts (CNN comme MLP) donnent des poids identiques au bit près.
- **Témoins ajoutés** (MLP sur pixels, capteurs 360°) après avoir vu les premiers résultats : sans eux, on aurait attribué au CNN un gain qui vient surtout de l'information contenue dans l'image.
- Le module de configuration s'appelle `config_vision.py` et ajoute le dossier de l'étape 3 **à la fin** du chemin d'import : ainsi `main.py` désigne bien le visualiseur de l'étape 4 et `config` celui de l'étape 3.

---

## 7. Le code, fichier par fichier

| Fichier | Rôle |
|---|---|
| `config_vision.py` | taille de l'image, canaux, architecture du CNN ; importe la configuration de l'étape 3 |
| `vision.py` | `MondesVision` (hérite de `Mondes`) : rendu vectorisé de l'image égocentrique |
| `reseaux_vision.py` | `EncodeurCNN`, `ActeurCritiqueCNN` |
| `ppo_vision.py` | entraînement (`--reseau cnn` ou `mlp`) avec le PPO de l'étape 3 |
| `temoin_360.py` | témoin : capteurs de l'étape 3 répartis sur 360° |
| `evaluation_vision.py` | 6 méthodes sur les 50 épisodes de test → `resultats/evaluation.csv` |
| `figures_vision.py` | 6 figures `eco4_*` dans `docs/assets/` |
| `main.py` | visualiseur pygame (touche A : CNN → MLP → capteurs) |
| `tests/test_etape4.py` | 16 tests : orientation de l'image, murs, mêmes trajectoires que l'étape 3, architecture, équivariance par translation, gradient jusqu'aux filtres, reproductibilité, témoin, CNN > capteurs |
| `resultats/` | `ppo_cnn.pt`, `ppo_mlp.pt`, `ppo_capteurs360.pt`, journaux d'entraînement, `evaluation.csv` |

Modifications de l'étape 3 : deux paramètres facultatifs dans `ppo.entrainer` et `evaluation.evaluer` (résultats inchangés, 16 tests OK).

### Lancer
```bash
cd projet_ecosysteme/etape4_vision
python main.py                     # regarder l'agent CNN (A : changer d'agent)
python ppo_vision.py               # ré-entraîner le CNN (≈ 30 à 50 min CPU)
python ppo_vision.py --reseau mlp  # témoin MLP (≈ 25 min)
python temoin_360.py               # témoin capteurs 360° (≈ 5 min)
python evaluation_vision.py        # tableau comparatif
python figures_vision.py           # figures dans docs/assets
```

---

## 8. Lien avec le cours

| Notion | Où on la voit ici |
|---|---|
| [CNN](cnn.md) | convolutions, pas, champ récepteur, partage des poids, filtres appris |
| [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md) | le témoin sur pixels et la tête dense du CNN |
| [Rétropropagation](retropropagation.md) | jusqu'aux filtres (test `test_le_gradient_atteint_les_filtres`) et vers l'entrée (saillance) |
| [Apprentissage par renforcement](apprentissage-renforcement.md) | PPO réutilisé tel quel ; c'est le passage « capteurs → pixels » de DQN-Atari |
| [Tensor (PyTorch)](tensor-pytorch.md) | format NCHW, `reshape` de l'observation plate en image |

---

## 9. Expériences à tenter
- **Plusieurs graines d'entraînement** (au moins 3 par agent) pour confirmer l'écart CNN / MLP de 2,5 graines.
- **Vue de face seulement** (carré placé devant la proie) ou **rochers opaques** : pour mesurer séparément l'effet du 360° et de la transparence sur les pixels.
- **Davantage de rayons** (par exemple 36) : des capteurs à la main peuvent-ils rattraper l'image ?
- **Augmentation de données** (petites rotations de l'image) ou **pooling** : plus d'invariance, moins de poids.
- **Images plus grandes** (64 × 64) ou **couleurs mélangées** (une seule image RVB « naturelle ») : le CNN creuse-t-il l'écart avec le MLP ?
- Prolongement vers l'étape 7 (*world model*) : un *Autoencodeur* qui compresse ces images en quelques nombres.

## 10. Limites
- Une seule graine d'entraînement par agent.
- Les « pixels » sont parfaits : pas de bruit, objets de forme connue. C'est bien plus facile qu'une vraie caméra.
- La comparaison pixels / capteurs mêle deux effets : la forme du réseau et la quantité d'information. Les témoins en séparent une partie, pas la totalité.
- L'entraînement est 6 à 12 fois plus lent : sur un vrai problème, le coût du rendu et des convolutions compte.

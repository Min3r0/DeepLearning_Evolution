---
title: Écosystème - Étape 3 - Apprentissage par renforcement
aliases: [Étape 3 écosystème, Renforcement écosystème, eco3, DQN et PPO]
tags: [projet, ecosysteme, apprentissage-par-renforcement, dqn, ppo, pytorch, retropropagation, descente-de-gradient]
type: projet-etape
projet: "[Projet Écosystème - MOC](projet-ecosysteme-moc.md)"
créé: 2026-12-11
statut: terminé
---

# 🎯 Étape 3 — Apprentissage par renforcement (DQN puis PPO)

> [!NOTE]
> **En une phrase**
> Plus de population ni d'évolution : **une seule proie apprend** pendant des milliers d'épisodes, guidée par des **récompenses** (+1 par graine, −5 si elle meurt). Son réseau est corrigé par **[Descente de gradient](descente-gradient.md)** : une [Fonction de perte](fonction-perte.md) mesure l'erreur, la [Rétropropagation](retropropagation.md) de PyTorch calcule les gradients et un [optimiseur](optimiseur-torch-optim.md) (Adam) met à jour les poids. Face aux prédateurs **évolués à l'étape 2**, sur les mêmes 50 épisodes de test, **DQN** mange **11,4 graines** par épisode et **PPO 14,6**, contre **8,1** pour les proies évoluées de l'étape 2 et 1,2 au hasard.

**Projet :** [Projet Écosystème - MOC](projet-ecosysteme-moc.md) · **Étape précédente :** [Écosystème - Étape 2 - Proies et prédateurs](etape2-proies-predateurs.md) · **Étape suivante :** [Écosystème - Étape 4 - Vision par pixels](etape4-vision.md) · **Concepts :** [Apprentissage par renforcement](apprentissage-renforcement.md), [Fonction de perte](fonction-perte.md), [Rétropropagation](retropropagation.md), [Descente de gradient](descente-gradient.md), [Optimiseur (torch.optim)](optimiseur-torch-optim.md), [Tensor (PyTorch)](tensor-pytorch.md)
**Code :** [`projet_ecosysteme/etape3_renforcement/`](../projet_ecosysteme/etape3_renforcement) (PR #10 DQN, PR #12 PPO)

![eco3_visualiseur_ppo](assets/eco3_visualiseur_ppo.png)
*Le visualiseur avec l'agent PPO : la proie (jaune) et ses 9 rayons (vert = graine, rouge = prédateur, gris = obstacle), les deux prédateurs évolués (rouge). À droite, la probabilité π(a | s) de chacune des 6 actions.*

---

## 1. Ce qui change par rapport aux étapes 1 et 2

| | Étapes 1 et 2 (neuroévolution) | Étape 3 (renforcement) |
|---|---|---|
| Qui apprend ? | une **population** (60 à 160 cerveaux) | **un seul** cerveau |
| Signal | une *fitness* par vie entière (étape 1) ou le nombre d'enfants (étape 2) | une **récompense à chaque pas** |
| Comment les poids changent | mutation aléatoire + sélection des meilleurs | **gradient** de la perte : chaque poids bouge dans la direction qui réduit l'erreur |
| Outil | NumPy, sans dérivée | **PyTorch** : tenseurs, autograd, `torch.optim.Adam` |
| Réseau | MLP 28 → 12 → 2 (374 poids) | MLP 28 → 64 → 64 → 6 (6 406 poids ; acteur + critique de PPO : 12 487) |
| Sorties | rotation et vitesse continues | **6 actions discrètes** |

> [!NOTE]
> **Pourquoi garder les yeux de l'étape 2 ?**
> La proie de l'étape 3 voit exactement comme les proies de l'étape 2 : 9 rayons sur 240°, chacun mesurant la proximité d'une **graine**, d'un **obstacle** et d'un **prédateur**, plus son **énergie** (28 entrées). On peut donc faire jouer les proies **évoluées** de l'étape 2 dans le même environnement et comparer, à armes égales, l'évolution et le renforcement.

---

## 2. L'environnement (`environnement.py`)

C'est le monde de l'étape 2 vu par **une** proie : arène 900 × 900, trois rochers, **40 graines** (une graine mangée repousse aussitôt ailleurs) et **2 prédateurs**. Les prédateurs utilisent des cerveaux **évolués à l'étape 2** (36 prédateurs vivants à t = 60 000, extraits par `extraire_cerveaux.py`). Ils sont **figés** : ils n'apprennent plus.

L'interface est celle de Gymnasium, la bibliothèque standard du renforcement :

```python
obs = env.reinitialiser()                        # état initial s₀, tableau (B, 28)
obs, recompense, fini, infos = env.pas(actions)  # on applique a_t, on reçoit r_t et s_{t+1}
```

| Élément | Valeur | Rôle |
|---|---|---|
| État $s$ | 28 nombres dans [0 ; 1] | ce que la proie perçoit |
| Actions $a$ | {gauche, tout droit, droite} × {lent 0,3 ; vite 1,0} = **6** | DQN a besoin d'un ensemble fini d'actions |
| Récompense $r$ | **+1** par graine, **−5** à la mort | ce que l'on veut maximiser |
| Fin d'épisode | mangée ou morte de faim (**terminal**), ou 1 000 pas (**tronqué**) | |
| Mondes parallèles | DQN : 8, PPO : 16 | plus de données par seconde (≈ 12 000 pas/s sur CPU) |

> [!WARNING]
> **Terminal ou tronqué : une distinction importante**
> Quand la proie meurt, l'avenir vaut 0 : on ne « prolonge » pas la valeur. Quand l'épisode s'arrête parce que 1 000 pas sont écoulés, la proie est toujours vivante : son avenir aurait continué. Traiter cette fin comme une mort apprendrait à l'agent que « vivre longtemps tue ». L'environnement renvoie donc `infos["terminal"]` et `infos["tronque"]` séparément. DQN ne coupe le bootstrap que sur `terminal` ; PPO ajoute $\gamma V(s_\text{final})$ à la dernière récompense d'un épisode tronqué.

---

## 3. DQN — apprendre la valeur des actions (`dqn.py`)

### 3.1 L'idée
On apprend une fonction $Q(s, a)$ : le **retour** attendu (somme des récompenses futures, actualisées par $\gamma = 0{,}99$) si l'on joue $a$ dans l'état $s$, puis que l'on joue au mieux. L'agent choisit ensuite simplement $\arg\max_a Q(s, a)$. Voir [Apprentissage par renforcement](apprentissage-renforcement.md) § 3.

L'**équation de Bellman** relie $Q$ à lui-même : $Q(s,a) = r + \gamma \max_{a'} Q(s', a')$. On transforme cette égalité en [Fonction de perte](fonction-perte.md) :

$$y = r + \gamma\,(1 - \text{terminal})\; Q_\text{cible}\big(s',\ \arg\max_{a'} Q(s', a')\big) \qquad L = \text{Huber}\big(Q(s,a) - y\big)$$

puis `perte.backward()` ([Rétropropagation](retropropagation.md)) et `optimiseur.step()` ([Descente de gradient](descente-gradient.md) avec [Adam](optimiseur-torch-optim.md)).

```mermaid
flowchart LR
    E["8 mondes"] -->|"s, a, r, s'"| M[("Mémoire de rejeu<br/>100 000 transitions")]
    Q["Réseau Q<br/>28→64→64→6"] -->|"ε-greedy"| E
    M -->|"mini-lot de 128<br/>tiré au hasard"| L["Perte de Huber<br/>Q(s,a) − y"]
    C["Réseau cible<br/>(copie figée)"] -->|"y = r + γ Q_cible(s', …)"| L
    L -->|"backward() + Adam"| Q
    Q -.->|"copie toutes les<br/>2 000 mises à jour"| C
```

### 3.2 Les trois astuces qui rendent DQN stable
1. **Mémoire de rejeu** : on n'apprend pas sur la transition qui vient d'arriver, mais sur un **mini-lot tiré au hasard** dans les 100 000 dernières. Les exemples successifs sont très corrélés (la proie voit presque la même chose d'un pas à l'autre) ; les mélanger rapproche de l'hypothèse « données indépendantes » de la descente de gradient stochastique.
2. **Réseau cible** : la cible $y$ est calculée avec une **copie figée** du réseau, recopiée toutes les 2 000 mises à jour. Sinon on poursuit une cible qui bouge à chaque pas.
3. **ε-greedy** : avec la probabilité ε, l'agent joue au hasard (**exploration**). ε décroît linéairement de 1 à 0,05 sur les 150 000 premiers pas.

On utilise la variante **Double DQN** : le réseau en cours d'apprentissage **choisit** l'action $a'$ et le réseau cible l'**évalue**. Cela réduit la surestimation systématique de $\max Q$.

### 3.3 Hyperparamètres (`config.py → DQN`)
| Paramètre | Valeur | Commentaire |
|---|---|---|
| Pas d'entraînement | 1 000 000 (8 mondes) | 290 s sur un cœur de CPU, 1 262 épisodes |
| γ | 0,99 | horizon ≈ 1 / (1 − γ) = 100 pas |
| Optimiseur | Adam, lr = 5·10⁻⁴, norme du gradient ≤ 10 | |
| Mini-lot / mémoire | 128 / 100 000 | |
| Mises à jour | **une par pas** des 8 mondes, soit ≈ 124 000 | le réglage décisif, voir § 6 |
| ε | 1 → 0,05 sur 150 000 pas | |

---

## 4. PPO — apprendre directement la politique (`ppo.py`)

### 4.1 L'idée
Au lieu d'estimer la valeur de chaque action, PPO apprend directement une **politique stochastique** $\pi_\theta(a \mid s)$ : une probabilité pour chacune des 6 actions (softmax des sorties de l'**acteur**). Un second réseau, le **critique**, estime la valeur $V(s)$ de l'état. Il sert de référence pour juger les actions : une action est bonne si elle a fait **mieux que prévu**. C'est l'**avantage** $A_t$, estimé par GAE (*Generalized Advantage Estimation*) :

$$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t) \qquad A_t = \delta_t + \gamma\lambda\,\delta_{t+1} + (\gamma\lambda)^2 \delta_{t+2} + \dots$$

### 4.2 La perte « clippée »
Après chaque collecte (16 mondes × 128 pas = 2 048 transitions), on fait 4 époques de descente de gradient sur

$$L = -\min\big(\rho_t A_t,\ \text{clip}(\rho_t, 1-\varepsilon, 1+\varepsilon)\,A_t\big) + c_v\,\big(V(s_t) - \hat R_t\big)^2 - c_e\,\mathcal{H}\big(\pi(\cdot \mid s_t)\big)$$

avec $\rho_t = \pi_\text{nouveau}(a_t \mid s_t) / \pi_\text{ancien}(a_t \mid s_t)$ et ε = 0,2. Le *clip* empêche la nouvelle politique de trop s'éloigner de celle qui a collecté les données. Au-delà de ±20 %, le gradient de l'acteur devient nul (vérifié par `test_perte_ppo_clip_coupe_le_gradient`). Le bonus d'**entropie** $\mathcal{H}$ garde un peu d'exploration.

```mermaid
flowchart LR
    P["Politique π_θ<br/>(acteur)"] -->|"tirage des actions"| E["16 mondes × 128 pas"]
    E -->|"2 048 transitions"| G["Avantages GAE<br/>(critique V)"]
    G --> L["Perte clippée<br/>+ critique − entropie"]
    L -->|"4 époques × 4 mini-lots<br/>backward() + Adam"| P
```

### 4.3 Hyperparamètres (`config.py → PPO`)
| Paramètre | Valeur |
|---|---|
| Pas d'entraînement | 2 000 000 (16 mondes), 255 s CPU, 977 itérations, 2 577 épisodes |
| Réseaux | acteur 28 → 64 → 64 → 6 et critique 28 → 64 → 64 → 1 (tanh) ; dernière couche de l'acteur initialisée très petite → politique de départ uniforme |
| γ / λ | 0,99 / 0,95 |
| clip / c_v / c_e | 0,2 / 0,5 / 0,01 |
| Optimiseur | Adam, lr = 3·10⁻⁴, norme du gradient ≤ 0,5 |

---

## 5. Résultats

Les méthodes sont comparées sur **les mêmes 50 épisodes de test** (`evaluation.py`, mondes tirés avec la graine 1 000), sans exploration.

| Méthode | Graines / épisode | Survie (pas) | Mangée | Morte de faim | Survit 1 000 pas |
|---|---|---|---|---|---|
| Hasard | 1,2 ± 1,2 | 562 | 28 % | 68 % | 4 % |
| Neuroévolution (37 proies évoluées de l'étape 2) | 8,1 ± 5,0 | 696 | 50 % | 10 % | 40 % |
| **DQN** (1 M de pas) | **11,4** ± 6,3 | 689 | 56 % | 2 % | 42 % |
| **PPO** (2 M de pas, action la plus probable) | **14,6** ± 6,5 | 775 | 44 % | 0 % | 56 % |
| PPO (action tirée selon π) | 16,5 ± 7,4 | 767 | 50 % | 0 % | 50 % |

![eco3_comparaison](assets/eco3_comparaison.png)

![eco3_apprentissage](assets/eco3_apprentissage.png)
*Graines par épisode pendant l'entraînement (moyenne glissante sur 200 épisodes, donc avec l'exploration : ε pour DQN, tirage pour PPO). DQN rejoint le niveau de la neuroévolution vers 250 000 pas puis progresse lentement jusqu'à ≈ 10 ; PPO monte régulièrement jusqu'à ≈ 18.*

### 5.1 Ce que les agents ont appris (réflexes)
Même méthode qu'aux étapes 1 et 2 : on montre au réseau un **seul objet** sur un **seul rayon** et on lit l'action choisie. La corrélation entre l'angle de l'objet et la rotation vaut +1 pour « je me tourne vers l'objet » et −1 pour « je m'en détourne ».

| Réflexe | Neuroévolution (étape 2) | DQN | PPO |
|---|---|---|---|
| Graine : attirance | +0,24 | −0,58 (Q presque égaux, voir ci-dessous) | **+0,77** |
| Prédateur : fuite | −0,64 | −0,26 | **−0,83** |
| Vitesse quand rien n'est en vue | – | 1,0 | 0,95 |

![eco3_reflexes](assets/eco3_reflexes.png)

**Lecture :**
- **PPO** a appris exactement le comportement attendu : graine à gauche → « vite ← », graine à droite → « vite → », graine en face → « vite ↑ ». Avec un prédateur, il fait l'inverse : prédateur à droite ou en face → « vite ← », prédateur à gauche → « vite → ». Ses réflexes sont **plus nets** que ceux des proies évoluées pendant 60 000 pas.
- **DQN** n'a des préférences marquées que pour un objet **droit devant** : il fonce sur une graine en face et se détourne d'un prédateur en face. Pour un objet sur le côté, ses 6 valeurs Q diffèrent de moins de 0,02. L'argmax devient alors presque arbitraire, d'où une corrélation négative pour les graines, qui n'est pas significative. C'est une limite connue de DQN : une seule action est mise à jour par transition, et sur un pas de temps tourner de 17° change très peu le retour attendu.

![eco3_trajectoires](assets/eco3_trajectoires.png)

### 5.2 Courbes internes
![eco3_dqn_perte](assets/eco3_dqn_perte.png)
*DQN : la perte de Huber reste faible (≈ 0,01). La valeur Q moyenne des actions jouées monte de 0 à ≈ 0,85, **sans s'être stabilisée** à 1 M de pas. L'ordre de grandeur est cohérent : à ≈ 11 graines pour 1 000 pas, l'horizon de ≈ 100 pas rapporte ≈ 1 graine, moins le risque de mort. La montée continue suggère qu'un entraînement plus long améliorerait encore DQN.*

![eco3_ppo_mesures](assets/eco3_ppo_mesures.png)
*PPO : l'entropie passe de 1,79 (6 actions équiprobables) à ≈ 0,5 – 0,6. La politique devient plus décidée, mais garde du hasard. Environ 4 % des ratios sont « clippés » à chaque mise à jour, et la perte du critique reste stable autour de 0,3.*

---

## 6. Réglages et décisions (journal)

> [!NOTE]
> **Réglage de DQN (8 essais, 2026-12-11)**
> - Premier essai, 300 000 pas avec une mise à jour **tous les 4 pas** : **2,1** graines/épisode, à peine mieux que le hasard.
> - Une mise à jour **à chaque pas** (500 000 pas) : 8,8 graines ; avec lr = 2,5·10⁻⁴ : 11,0 ; γ = 0,98 : 9,2.
> - 1 000 000 de pas avec une mise à jour à chaque pas : **11,4** (lr 5·10⁻⁴, retenu) ; 10,6 (lr 2,5·10⁻⁴) ; 10,5 (ε sur 300 000 pas).
> - Le facteur décisif a été le **nombre de descentes de gradient**, pas la quantité de données.

> [!NOTE]
> **Réglage de PPO (3 essais de 1 000 000 de pas)**
> Réglages standard : 18,1 graines (test, action la plus probable) ; entropie 0,003 : 17,9 ; lr 10⁻³ : 14,9. Les réglages standard ont été retenus et entraînés sur 2 000 000 de pas. La version finale fait 14,6 en action la plus probable et 16,5 en tirage. L'écart avec l'essai à 1 M montre une **variance d'entraînement** notable, et une seule graine a été utilisée.

- **Prédateurs figés** plutôt qu'appris en même temps : une cible fixe rend le problème stationnaire, condition de convergence de DQN. Les faire apprendre aussi serait du *self-play* multi-agent (voir [Co-évolution](co-evolution.md)).
- **Actions discrètes** pour les deux méthodes : DQN l'impose, et cela rend la comparaison équitable. PPO saurait aussi gérer des actions continues (loi normale) : voir les expériences.
- **Reproductibilité** : graine 42 pour l'entraînement, graine 1 000 pour les tests, un seul fil de calcul PyTorch. Deux entraînements DQN de 1 M de pas ont donné exactement 11,42, et un test vérifie que deux entraînements courts donnent des poids identiques au bit près.

---

## 7. Le code, fichier par fichier

| Fichier | Rôle |
|---|---|
| `config.py` | monde, proie, prédateurs, actions, récompenses, hyperparamètres DQN et PPO |
| `environnement.py` | classe `Mondes` : B mondes vectorisés, perception par rayons, prédateurs évolués, récompenses |
| `reseaux.py` | `ReseauQ` et `ActeurCritique` (`nn.Module`) |
| `dqn.py` | `MemoireRejeu`, ε-greedy, `perte_dqn` (Double DQN, Huber), boucle d'entraînement |
| `ppo.py` | `avantages_gae`, `perte_ppo` (clip + critique + entropie), boucle collecte / mise à jour |
| `evaluation.py` | 50 épisodes de test identiques pour toutes les méthodes → `resultats/evaluation.csv` |
| `figures.py` | 6 figures `eco3_*` dans `docs/assets/` |
| `main.py` | visualiseur pygame (touche A : DQN → PPO → neuroévolution → hasard) |
| `extraire_cerveaux.py` | cerveaux de l'étape 2 → `resultats/cerveaux_etape2.npz` |
| `tests/test_etape3.py` | 16 tests |

### Lancer
```bash
cd projet_ecosysteme/etape3_renforcement
pip install torch --index-url https://download.pytorch.org/whl/cpu   # PyTorch CPU (plus léger)
python main.py --agent ppo     # regarder l'agent PPO
python dqn.py                  # ré-entraîner DQN (≈ 5 min)
python ppo.py                  # ré-entraîner PPO (≈ 4 min)
python evaluation.py           # tableau comparatif
python figures.py              # figures dans docs/assets
```

---

## 8. Lien avec le cours

| Notion | Où on la voit ici |
|---|---|
| [Fonction de perte](fonction-perte.md) | Huber pour DQN, perte clippée + MSE du critique + entropie pour PPO |
| [Rétropropagation](retropropagation.md) | `perte.backward()` : autograd calcule le gradient de chaque poids |
| [Descente de gradient](descente-gradient.md) | stochastique, par mini-lots (128 pour DQN, 512 pour PPO) |
| [Optimiseur (torch.optim)](optimiseur-torch-optim.md) | `torch.optim.Adam` + `clip_grad_norm_` |
| [Tensor (PyTorch)](tensor-pytorch.md) | observations converties en tenseurs `float32`, `requires_grad` des poids |
| [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md) | tous les réseaux sont des MLP 28 → 64 → 64 → sorties |
| [Neuroévolution](neuroevolution.md) | la référence battue : même problème, optimisation sans gradient |

---

## 9. Expériences à tenter
- **PPO à actions continues** : une loi normale sur (rotation, vitesse), comme la sortie du MLP de l'étape 2.
- **Plusieurs graines aléatoires** (au moins 3 par méthode) pour mesurer la variance d'entraînement.
- **Prédateurs qui apprennent aussi** (PPO multi-agent) : une course aux armements par gradient, à comparer à la [Co-évolution](co-evolution.md) de l'étape 2.
- **Dueling DQN, mémoire priorisée, n-step returns** : les améliorations classiques de DQN (*Rainbow*).
- **Voir en pixels** plutôt qu'avec 28 capteurs : fait à l'[étape 4](etape4-vision.md) (CNN, 27,0 graines).
- **Neuroévolution sur ce même environnement** (algorithme génétique de l'étape 1 sur des MLP 28 → 64 → 64 → 6) pour comparer à budget égal en nombre de pas.

## 10. Limites
- Une seule graine d'entraînement par méthode. Le classement PPO > DQN > neuroévolution est net sur 50 épisodes de test, mais l'ampleur des écarts reste à confirmer.
- La comparaison avec la neuroévolution n'est pas à budget égal : les proies de l'étape 2 ont évolué dans un autre contexte (population, prairie limitée, 36 prédateurs qui co-évoluaient). Elles jouent ici « à l'extérieur ».
- Les prédateurs reçoivent une énergie constante (0,5) en entrée : ils ne sont jamais affamés ni repus.

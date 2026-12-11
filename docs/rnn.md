---
title: RNN
aliases: [Réseau récurrent, Réseau de neurones récurrent, Recurrent Neural Network, GRU, RNN (réseau récurrent)]
tags: [concept, deep-learning, rnn, gru, memoire, sequences, pytorch]
type: concept
créé: 2026-12-11
modifié: 2026-12-11
statut: complet
---

# 🔁 RNN — réseau de neurones récurrent

> [!NOTE]
> **En une phrase**
> Un **RNN** traite une **séquence** pas à pas en gardant un **état caché** $h_t$ qu'il se transmet à lui-même : $h_t = f(x_t, h_{t-1})$. Cet état résume tout le passé, c'est la **mémoire** du réseau. Les mêmes poids servent à chaque pas de temps (partage des poids **dans le temps**, comme le [CNN](cnn.md) partage ses poids **dans l'espace**).

**Index :** [Deep Learning - MOC](deep-learning-moc.md) · **Prérequis :** [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md), [Fonction d'activation](fonction-activation.md), [Rétropropagation](retropropagation.md) · **Suite :** [LSTM](lstm.md) · **Mis en pratique :** [Écosystème - Étape 5 - Mémoire et saisons](etape5-memoire.md)

---

## 1. Pourquoi une mémoire ?

Un [MLP](perceptron-multicouche-mlp.md) ou un [CNN](cnn.md) calcule sa sortie à partir de l'entrée **du moment** : $y_t = f(x_t)$. Deux situations identiques à l'instant $t$ reçoivent la même réponse, quel que soit leur passé. C'est suffisant quand l'entrée contient toute l'information utile (on dit que le problème est **markovien**), mais pas quand une partie de l'information est **cachée** :
- une phrase : le sens d'un mot dépend des mots précédents ;
- une série temporelle : la tendance ne se lit pas sur une seule valeur ;
- l'[étape 5 du projet Écosystème](etape5-memoire.md) : la nuit, la proie ne voit plus les graines qu'elle voyait l'instant d'avant, mais elle peut s'en souvenir.

En [Apprentissage par renforcement](apprentissage-renforcement.md), on parle alors de problème **partiellement observable** (POMDP) : l'observation $o_t$ ne suffit pas, il faut une **croyance** sur l'état du monde, construite à partir de l'historique $o_1, \dots, o_t$. Le RNN apprend à la construire.

---

## 2. Le RNN simple (Elman, 1990)

$$h_t = \tanh\big(W_x\, x_t + W_h\, h_{t-1} + b\big) \qquad y_t = W_y\, h_t + c$$

- $h_0 = 0$ (mémoire vide au début de la séquence) ;
- $W_x$, $W_h$, $W_y$ sont **les mêmes à chaque pas** : un RNN qui lit 1 000 pas n'a pas plus de poids qu'un RNN qui en lit 10.

### 2.1 Déroulement dans le temps
On peut « dérouler » le RNN : c'est alors un réseau profond, avec une couche par pas de temps, dont toutes les couches partagent leurs poids.

```mermaid
flowchart LR
    h0["h₀ = 0"] --> C1["cellule"]
    x1["x₁"] --> C1
    C1 -->|h₁| C2["cellule"]
    x2["x₂"] --> C2
    C2 -->|h₂| C3["cellule"]
    x3["x₃"] --> C3
    C3 -->|h₃| S["…"]
    C1 --> y1["y₁"]
    C2 --> y2["y₂"]
    C3 --> y3["y₃"]
```

### 2.2 Exemple calculé à la main
RNN à **un seul neurone**, $W_h = 0{,}5$, $W_x = 1$, $b = 0$, entrée $x = (1, 0, 0)$ : une impulsion, puis rien.

| $t$ | calcul | $h_t$ |
|---|---|---|
| 1 | $\tanh(0{,}5 \times 0 + 1 \times 1)$ | 0,7616 |
| 2 | $\tanh(0{,}5 \times 0{,}7616 + 0)$ | 0,3634 |
| 3 | $\tanh(0{,}5 \times 0{,}3634 + 0)$ | 0,1797 |

L'impulsion du pas 1 est encore « dans » $h_3$, mais elle s'efface : divisée par environ 2 à chaque pas.

*Calcul vérifié avec PyTorch.*

---

## 3. Apprendre : la rétropropagation dans le temps (BPTT)

Le réseau déroulé est un graphe de calcul ordinaire : la [Rétropropagation](retropropagation.md) s'y applique telle quelle. Le gradient de la perte par rapport à $W_h$ est la **somme** des contributions de chaque pas. Pour l'exemple ci-dessus :

$$\frac{\partial h_3}{\partial x_1} = W_x\,(1-h_1^2)\; W_h\,(1-h_2^2)\; W_h\,(1-h_3^2) = 0{,}088$$

alors que $\partial h_3 / \partial x_3 = 0{,}968$. **Chaque pas remontés multiplie le gradient par $W_h\,(1 - h^2)$.**

### 3.1 Le gradient qui disparaît (ou explose)
Ce produit de facteurs se comporte comme une puissance :
- si les facteurs sont **< 1**, le gradient **s'évanouit** exponentiellement : le réseau ne peut pas apprendre de dépendances longues ;
- s'ils sont **> 1**, il **explose** : l'apprentissage diverge (d'où l'**écrêtage du gradient**, `clip_grad_norm_`).

Mesuré avec PyTorch sur 30 pas ($\partial h_{30} / \partial x_1$, entrée $0{,}5$ au premier pas) :

| $W_h$ | gradient | pourquoi |
|---|---|---|
| 0,5 | $7 \times 10^{-10}$ | facteurs ≈ 0,5 : évanouissement |
| 1,0 | 0,03 | limite |
| 2,0 | $2 \times 10^{-22}$ | $h$ sature près de 1, donc $1 - h^2 \approx 0$ : évanouissement aussi ! |

C'est le problème identifié par Hochreiter (1991) et Bengio et al. (1994). Les solutions : des **portes** ([LSTM](lstm.md), GRU), qui laissent passer l'information (et le gradient) sans la multiplier à chaque pas.

### 3.2 BPTT tronquée
Sur de longues séquences, on ne rétropropage que sur des tronçons de $L$ pas (à l'étape 5 : $L = 64$). Le tronçon suivant repart de l'état caché calculé, **sans** gradient au-delà. La mémoire, elle, n'est pas tronquée : $h$ continue de circuler pendant tout l'épisode. Seule la **portée de l'apprentissage** est limitée.

> [!WARNING]
> **Un souvenir ne s'apprend que si le gradient relie le moment où l'on retient à celui où l'on s'en sert**
> Pour apprendre à **écrire** une information dans $h$ au temps $t_1$, il faut un gradient venu de l'instant $t_2$ où elle sert. Si $t_2 - t_1$ dépasse la fenêtre de BPTT (ou si le gradient s'est évanoui en route), rien ne pousse le réseau à retenir. C'est ce qui s'est passé lors des deux premiers essais de l'[étape 5](etape5-memoire.md) : il fallait se souvenir d'une oasis 200 à 400 pas plus tard, avec $L = 32$, et le GRU n'a rien retenu.

---

## 4. Le GRU (Cho et al., 2014)

Le **Gated Recurrent Unit** ajoute deux **portes** (des sigmoïdes entre 0 et 1) qui décident quoi garder et quoi écrire. Convention de PyTorch (`nn.GRU`, `nn.GRUCell`) :

$$\begin{aligned}
r_t &= \sigma(W_r x_t + U_r h_{t-1} + b_r) && \text{porte de réinitialisation}\\
z_t &= \sigma(W_z x_t + U_z h_{t-1} + b_z) && \text{porte de mise à jour}\\
\tilde h_t &= \tanh\big(W_n x_t + r_t \odot (U_n h_{t-1}) + b_n\big) && \text{proposition}\\
h_t &= z_t \odot h_{t-1} + (1 - z_t) \odot \tilde h_t
\end{aligned}$$

- $z_t \approx 1$ : on **garde** l'ancien état tel quel. Le gradient le traverse sans être écrasé par une tanh.
- $z_t \approx 0$ : on **remplace** par la proposition.
- $r_t$ choisit quelle part du passé sert à fabriquer la proposition.

### 4.1 Exemple : retenir une impulsion pendant 30 pas
GRU à un neurone, réglé à la main : $z = \sigma(-8x + 4)$ (on **écrit** quand $x = 1$, on **garde** quand $x = 0$), proposition $\tilde h = \tanh(2x)$. Même entrée que le RNN simple ($x_1 = 1$, puis des zéros), comparé à un RNN simple $h_t = \tanh(0{,}5\,h_{t-1} + 2x_t)$ :

| | $h_1$ | $h_2$ | $h_3$ | $h_{11}$ | $h_{31}$ | $\partial h_{31}/\partial x_1$ |
|---|---|---|---|---|---|---|
| RNN simple | 0,964 | 0,448 | 0,220 | 0,0009 | 0,0000 | $10^{-10}$ |
| GRU | 0,947 | 0,930 | 0,913 | 0,790 | 0,549 | 0,16 |

Le GRU garde l'information (et un gradient utilisable) 30 pas plus tard. *Calculs vérifiés avec `torch.nn.GRUCell`.*

### 4.2 Nombre de poids
Une cellule GRU de $n_x$ entrées et $n_h$ neurones a $3\,(n_x n_h + n_h^2 + 2 n_h)$ poids (PyTorch met deux biais par bloc). À l'étape 5 : $3 \times (64 \cdot 64 + 64 \cdot 64 + 128) = 24\,960$ poids.

---

## 5. En PyTorch

```python
import torch
from torch import nn

cellule = nn.GRUCell(input_size=32, hidden_size=64)       # un pas à la fois (boucle écrite à la main)
h = torch.zeros(16, 64)                                    # 16 mondes, mémoire vide
for t in range(100):
    x = torch.rand(16, 32)                                 # observation du pas t
    h = cellule(x, h)                                      # nouvelle mémoire

gru = nn.GRU(input_size=32, hidden_size=64)                # toute une séquence d'un coup
sorties, h_final = gru(torch.rand(100, 16, 32))            # (temps, lot, entrées) -> (100, 16, 64), (1, 16, 64)
```
À l'étape 5, on utilise `GRUCell` dans une boucle, parce qu'il faut **remettre la mémoire à zéro** au milieu d'une séquence quand un épisode se termine (`h = h * (1 - debut)`).

---

## 6. Repères historiques
| Année | Étape |
|---|---|
| 1982 | Hopfield : réseau récurrent comme mémoire associative |
| 1986–1990 | Jordan, puis **Elman** : RNN simples pour les séquences |
| 1990 | Werbos : rétropropagation dans le temps (BPTT) |
| 1991–1994 | Hochreiter, Bengio et al. : le **gradient qui disparaît** |
| 1997 | Hochreiter et Schmidhuber : [LSTM](lstm.md) |
| 2014 | Cho et al. : **GRU** ; Sutskever et al. : traduction *seq2seq* avec des LSTM |
| 2017 | Vaswani et al. : le **Transformer** remplace la récurrence par l'attention pour le texte |
| 2019 | Kapturowski et al., R2D2 : agents récurrents (LSTM) en apprentissage par renforcement sur Atari |

---

## 7. Ce qu'on a observé à l'étape 5
Détails : [Écosystème - Étape 5 - Mémoire et saisons](etape5-memoire.md). La proie vit des **saisons** (l'oasis change de place tous les 250 pas) et des **nuits** (40 pas sur 100 où elle ne voit plus les graines). Même PPO, 5 M de pas, 200 épisodes de test identiques :

| Agent | Graines / épisode | Effacer la mémoire au crépuscule |
|---|---|---|
| MLP sans mémoire | 8,0 | – |
| MLP qui voit les 4 dernières observations | 8,9 | – |
| **GRU** | 9,0 | 9,1 : **aucun effet** |
| [LSTM](lstm.md) | **10,3** | 8,0 : **−2,3 ± 0,7** |
| oracle (voit les graines la nuit) | 13,9 | – |

- Le GRU **n'a pas appris** à se servir de sa mémoire : la lui effacer ne change rien. Avoir une mémoire ne suffit pas, il faut que l'entraînement trouve comment s'en servir.
- Une **sonde linéaire** (régression ridge sur les 64 neurones de $h$) retrouve pourtant la distance à l'oasis la nuit dans les deux réseaux récurrents (R² 0,41 GRU, 0,32 LSTM) et plus du tout dans le MLP (0,04). L'information est dans $h$, mais le GRU ne l'utilise pas pour agir. La direction de l'oasis, elle, n'est codée linéairement par personne.
- Deux premiers mondes, où il fallait retenir une oasis **200 à 400 pas**, ont échoué : la BPTT était tronquée à 32 pas (§ 3.2). Le gradient ne relie jamais le moment où l'on mémorise à celui où l'on s'en sert. Les nuits de 40 pas tiennent dans des séquences de 64.

---

## 8. À retenir
- RNN = mêmes poids à chaque pas + un **état caché** transmis au pas suivant : $h_t = f(x_t, h_{t-1})$.
- Apprentissage : rétropropagation sur le réseau **déroulé** dans le temps (BPTT), souvent tronquée.
- Le gradient est un **produit** de facteurs, un par pas : il disparaît ou explose sur les longues durées.
- Les **portes** (GRU, [LSTM](lstm.md)) laissent passer l'information sans la multiplier : mémoire longue et gradient utilisable.
- En renforcement, une mémoire sert quand l'observation ne suffit pas (problème **partiellement observable**).

## Liens
[LSTM](lstm.md) · [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md) · [CNN](cnn.md) · [Fonction d'activation](fonction-activation.md) · [Rétropropagation](retropropagation.md) · [Descente de gradient](descente-gradient.md) · [Apprentissage par renforcement](apprentissage-renforcement.md) · [Écosystème - Étape 5 - Mémoire et saisons](etape5-memoire.md) · [Deep Learning - MOC](deep-learning-moc.md)

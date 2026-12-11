---
title: LSTM
aliases: [Long Short-Term Memory, Mémoire à long et court terme, LSTM (réseau récurrent)]
tags: [concept, deep-learning, rnn, lstm, memoire, sequences, pytorch]
type: concept
créé: 2026-12-11
modifié: 2026-12-11
statut: complet
---

# 🧠 LSTM — Long Short-Term Memory

> [!NOTE]
> **En une phrase**
> Le **LSTM** est un [RNN](rnn.md) dont la mémoire passe par une **cellule** $c_t$ qui n'est modifiée que par **additions**, sous le contrôle de trois **portes** (oubli, entrée, sortie). L'information, et le gradient, peuvent ainsi traverser des centaines de pas sans s'évanouir.

**Index :** [Deep Learning - MOC](deep-learning-moc.md) · **Prérequis :** [RNN](rnn.md), [Fonction d'activation](fonction-activation.md), [Rétropropagation](retropropagation.md) · **Mis en pratique :** [Écosystème - Étape 5 - Mémoire et saisons](etape5-memoire.md)

---

## 1. Le problème qu'il résout
Dans un [RNN](rnn.md) simple, chaque pas multiplie l'état par $W_h$ et le passe dans une tanh : sur $T$ pas, le gradient est un produit de $T$ facteurs, qui **disparaît** (ou explose). Le réseau ne peut pas apprendre qu'un événement d'il y a 100 pas compte pour la décision d'aujourd'hui.

Idée de Hochreiter et Schmidhuber (1997), le **carrousel d'erreur constante** : une voie mémoire $c_t$ où l'on ne fait qu'**ajouter** ou **effacer** de l'information,

$$c_t = f_t \odot c_{t-1} + i_t \odot g_t$$

Si la porte d'oubli $f_t$ vaut 1 et la porte d'entrée $i_t$ vaut 0, alors $c_t = c_{t-1}$ exactement, et $\partial c_t / \partial c_{t-1} = 1$ : ni évanouissement, ni explosion. (La porte d'oubli a été ajoutée en 2000 par Gers et al.)

---

## 2. Les équations (convention de PyTorch)

$$\begin{aligned}
i_t &= \sigma(W_i x_t + U_i h_{t-1} + b_i) && \text{porte d'entrée : écrire ?}\\
f_t &= \sigma(W_f x_t + U_f h_{t-1} + b_f) && \text{porte d'oubli : garder ?}\\
g_t &= \tanh(W_g x_t + U_g h_{t-1} + b_g) && \text{contenu proposé}\\
o_t &= \sigma(W_o x_t + U_o h_{t-1} + b_o) && \text{porte de sortie : montrer ?}\\
c_t &= f_t \odot c_{t-1} + i_t \odot g_t && \text{cellule mémoire}\\
h_t &= o_t \odot \tanh(c_t) && \text{état visible}
\end{aligned}$$

```mermaid
flowchart LR
    cprev["c(t-1)"] -->|"× f (oubli)"| plus(("+"))
    g["g = tanh(…)"] -->|"× i (entrée)"| plus
    plus --> c["c(t)"]
    c -->|"tanh, × o (sortie)"| h["h(t)"]
    x["x(t), h(t-1)"] --> g
    x --> portes["portes i, f, o (sigmoïdes)"]
```

- **Deux états** : $c_t$ (la mémoire « longue », protégée) et $h_t$ (ce que le réseau montre aux couches suivantes et à lui-même au pas suivant).
- **Trois portes** apprises, toutes des sigmoïdes entre 0 et 1, calculées à partir de l'entrée et de $h_{t-1}$.
- Le gradient sur $c$ est multiplié par $f_t$ à chaque pas : si le réseau apprend $f \approx 1$, il passe.

### 2.1 Exemple à la main (un neurone)
Supposons les portes saturées : au pas 1, $i = 1$, $f = 0$, $g = 0{,}8$ ; ensuite $i = 0$, $f = 1$, et toujours $o = 1$.
- $c_1 = 0 \cdot c_0 + 1 \times 0{,}8 = 0{,}8$, $h_1 = \tanh(0{,}8) = 0{,}664$
- $c_2 = 1 \times 0{,}8 + 0 = 0{,}8$, $h_2 = 0{,}664$ … et ainsi de suite : **$c_{100} = 0{,}8$**.

La valeur écrite au pas 1 est restituée intacte au pas 100. Un RNN simple avec $W_h = 0{,}5$ l'aurait divisée par $2^{99}$.

---

## 3. LSTM ou GRU ?
| | LSTM | GRU |
|---|---|---|
| Portes | 3 (entrée, oubli, sortie) | 2 (mise à jour, réinitialisation) |
| États | $h$ et $c$ | $h$ seulement |
| Poids d'une cellule ($n_x$ entrées, $n_h$ neurones) | $4\,(n_x n_h + n_h^2 + 2 n_h)$ | $3\,(n_x n_h + n_h^2 + 2 n_h)$ |
| À l'étape 5 ($n_x = n_h = 64$) | **33 280** | **24 960** |
| En pratique | un peu plus expressif, référence historique | plus léger, souvent aussi bon |

Le GRU fusionne oubli et entrée en une seule porte ($z$ garde, $1 - z$ écrit) et n'a pas de cellule séparée. Les comparaisons publiées (Chung et al., 2014 ; Jozefowicz et al., 2015) ne trouvent pas de vainqueur général : cela dépend de la tâche.

---

## 4. En PyTorch

```python
import torch
from torch import nn

cellule = nn.LSTMCell(input_size=64, hidden_size=64)
h, c = torch.zeros(16, 64), torch.zeros(16, 64)          # deux états
for t in range(100):
    h, c = cellule(torch.rand(16, 64), (h, c))

lstm = nn.LSTM(input_size=64, hidden_size=64)
sorties, (h_n, c_n) = lstm(torch.rand(100, 16, 64))      # (temps, lot, entrées)
```
PyTorch range les poids des 4 blocs l'un sous l'autre dans `weight_ih` et `weight_hh`, dans l'ordre **i, f, g, o**. Astuce courante : initialiser le biais de la porte d'oubli à 1 pour que le réseau commence par **retenir**.

À l'étape 5, l'état $(h, c)$ est rangé dans un seul tenseur $[h, c]$ de 128 nombres, pour que la boucle de PPO traite GRU et LSTM de la même façon.

---

## 5. Repères historiques
| Année | Étape |
|---|---|
| 1991 | Hochreiter (mémoire de diplôme) : analyse du gradient qui disparaît |
| 1997 | Hochreiter et Schmidhuber : **LSTM** (carrousel d'erreur constante, portes d'entrée et de sortie) |
| 2000 | Gers, Schmidhuber et Cummins : **porte d'oubli** |
| 2009–2013 | Graves : écriture manuscrite, reconnaissance de la parole |
| 2014 | Sutskever et al. : traduction automatique *seq2seq* |
| 2016 | Google Translate passe aux LSTM (GNMT) |
| 2018–2019 | OpenAI Five (Dota 2), AlphaStar (StarCraft II) : agents de renforcement avec un LSTM au cœur |

---

## 6. Ce qu'on a observé à l'étape 5
Détails : [Écosystème - Étape 5 - Mémoire et saisons](etape5-memoire.md). Le même PPO avec un LSTM, un [GRU](rnn.md) et des témoins sans mémoire, dans un monde à saisons et à nuits (200 épisodes de test identiques) :

| | LSTM | GRU | MLP sans mémoire |
|---|---|---|---|
| Graines / épisode | **10,3** | 9,0 | 8,0 |
| dont la nuit | 1,5 | 1,8 | 1,7 |
| Survit 1 000 pas | **43 %** | 40 % | 32 % |
| Mémoire effacée au crépuscule | 8,0 (**−2,3**) | 9,1 (0,0) | – |
| Poids du réseau entier | 36 103 | 27 783 | 12 615 |

- Seul le LSTM **se sert** de sa mémoire : l'effacer coûte 2,3 graines, dont 1,7 le jour (il retrouve l'oasis plus vite au matin) et 0,6 la nuit.
- Ici, le LSTM a battu le GRU, mais sur **un seul entraînement** par réseau : c'est une observation, pas une règle (cf. § 3).
- Aucun des deux n'approche l'oracle qui voit la nuit (13,9, dont 5,6 la nuit) : la mémoire apprise reste très partielle.

---

## 7. À retenir
- Une **cellule** $c_t$ modifiée par addition : $c_t = f_t \odot c_{t-1} + i_t \odot g_t$ ; le gradient la traverse si $f \approx 1$.
- Trois portes sigmoïdes : **oubli** (garder), **entrée** (écrire), **sortie** (montrer).
- Deux états, $h$ et $c$ ; 4 blocs de poids (GRU : 3).
- Le LSTM a dominé le traitement des séquences de 1997 à l'arrivée du Transformer (2017), et reste courant en renforcement.

## Liens
[RNN](rnn.md) · [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md) · [Fonction d'activation](fonction-activation.md) · [Rétropropagation](retropropagation.md) · [Apprentissage par renforcement](apprentissage-renforcement.md) · [Écosystème - Étape 5 - Mémoire et saisons](etape5-memoire.md) · [Deep Learning - MOC](deep-learning-moc.md)

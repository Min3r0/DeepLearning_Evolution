---
title: Optimiseur (torch.optim)
aliases: [Optimiseur, torch.optim, Adam, Optimizer, Momentum]
tags: [concept, deep-learning, optimisation, pytorch]
type: concept
créé: 2026-12-11
---

# ⚙️ Optimiseur (`torch.optim`)

> [!NOTE]
> **Définition**
> Un **optimiseur** applique la règle de mise à jour des poids à partir des gradients calculés par la [Rétropropagation](retropropagation.md). La version la plus simple est la [Descente de gradient](descente-gradient.md) ($\theta \leftarrow \theta - \eta g$). Les optimiseurs modernes y ajoutent une **mémoire** des gradients passés (*momentum*) et/ou un **pas adapté à chaque paramètre** (RMSprop, Adam). En PyTorch, ils sont dans `torch.optim`.

Index : [Deep Learning - MOC](deep-learning-moc.md) · Mise en pratique : [Écosystème - Étape 3 - Apprentissage par renforcement](etape3-renforcement.md) (Adam pour DQN et PPO) · Outils : [Tensor (PyTorch)](tensor-pytorch.md)

## 1. Les principaux optimiseurs

Notations : $g_t = \nabla_\theta \mathcal{L}$ au pas $t$, $\eta$ le taux d'apprentissage, opérations élément par élément.

| Optimiseur | Mise à jour | Idée |
|---|---|---|
| **SGD** | $\theta \leftarrow \theta - \eta\, g_t$ | la descente de base |
| **SGD + momentum** ($\beta = 0{,}9$) | $v \leftarrow \beta v + g_t$ ; $\theta \leftarrow \theta - \eta v$ | une **bille qui roule** : accélère dans les directions constantes, amortit les oscillations |
| **RMSprop** | $s \leftarrow \rho s + (1-\rho) g_t^2$ ; $\theta \leftarrow \theta - \eta\, g_t / (\sqrt{s} + \epsilon)$ | divise par l'amplitude **récente** du gradient : un pas adapté à chaque paramètre |
| **Adam** (2014) | $m \leftarrow \beta_1 m + (1-\beta_1) g_t$ ; $v \leftarrow \beta_2 v + (1-\beta_2) g_t^2$ ; correction de biais $\hat m, \hat v$ ; $\theta \leftarrow \theta - \eta\, \hat m / (\sqrt{\hat v} + \epsilon)$ | **momentum + RMSprop**. Défauts : $\beta_1 = 0{,}9$, $\beta_2 = 0{,}999$, $\epsilon = 10^{-8}$ |
| **AdamW** | Adam + décroissance des poids découplée | standard actuel pour les grands modèles (Transformers) |

> [!NOTE]
> **Pourquoi Adam est le choix par défaut**
> Sa mise à jour $\hat m / \sqrt{\hat v}$ est **sans unité** : chaque poids avance d'environ $\eta$ par pas, quelle que soit l'échelle de son gradient. Le réglage de $\eta$ devient beaucoup moins sensible. À l'étape 3, DQN utilise Adam avec $\eta = 5 \cdot 10^{-4}$ et PPO avec $\eta = 3 \cdot 10^{-4}$ ($\epsilon = 10^{-5}$, valeur habituelle pour PPO).

## 2. Comparaison sur une vallée étroite (exemple calculé)

$f(x, y) = 0{,}05\,x^2 + 2\,y^2$ : la pente est 40 fois plus forte selon $y$ que selon $x$. Départ $(-9 ;\ 2)$, $f = 12{,}05$. Valeur de $f$ après 20 et 60 pas (PyTorch) :

| Optimiseur | $f$ après 20 pas | $f$ après 60 pas |
|---|---|---|
| SGD, $\eta = 0{,}1$ | 2,71 | 1,21 |
| SGD + momentum 0,9, $\eta = 0{,}1$ | 0,49 | **0,004** |
| RMSprop, $\eta = 0{,}1$ | 0,41 | 0,009 |
| Adam, $\eta = 0{,}3$ | 0,72 | 0,018 |

![optim_trajectoires](assets/optim_trajectoires.png)

**Lecture :** SGD descend immédiatement la pente raide (selon $y$), puis **rampe** le long de la vallée : son pas selon $x$ vaut $0{,}1 \times 0{,}1\,x$, soit seulement 1 % de l'écart par itération. Le momentum accumule la vitesse selon $x$ mais **oscille** autour du minimum. RMSprop et Adam normalisent chaque direction : RMSprop file droit le long de la vallée ; Adam, grâce à son momentum $m$, décrit un large arc puis se pose sur le minimum. Sur cet exemple simple, le momentum finit le plus bas. Sur un vrai réseau, aucun optimiseur n'est le meilleur partout : Adam est surtout **robuste** au choix de $\eta$.

## 3. Utilisation en PyTorch

```python
import torch
optimiseur = torch.optim.Adam(reseau.parameters(), lr=5e-4)       # on lui confie les poids à régler

for lot in donnees:
    perte = calculer_perte(reseau, lot)
    optimiseur.zero_grad()            # 1. remettre les .grad à zéro (sinon ils s'accumulent)
    perte.backward()                  # 2. rétropropagation : remplit p.grad pour chaque poids p
    torch.nn.utils.clip_grad_norm_(reseau.parameters(), 10.0)   # (optionnel) écrêtage
    optimiseur.step()                 # 3. mise à jour des poids selon la règle de l'optimiseur
```

Autres outils utiles :
- `torch.optim.lr_scheduler` (StepLR, CosineAnnealingLR…) : fait varier $\eta$ au cours de l'entraînement.
- `weight_decay=` : régularisation L2 (préférer `AdamW` avec Adam).
- `optimiseur.state_dict()` : sauvegarde l'état interne ($m$, $v$) pour reprendre un entraînement.

> [!WARNING]
> **Pièges**
> - Oublier `zero_grad()` : les gradients de plusieurs itérations s'additionnent.
> - Créer l'optimiseur **avant** de déplacer le modèle sur GPU, ou avec les paramètres d'un autre modèle : l'optimiseur doit recevoir les tenseurs qui seront réellement mis à jour. Par exemple, le réseau cible de DQN n'est **pas** confié à l'optimiseur : il est recopié avec `load_state_dict`.
> - Comparer deux optimiseurs avec le même $\eta$ : leurs échelles diffèrent (Adam ~$10^{-3}$, SGD ~$10^{-1}$).

## 🔗 Notions liées
- [Descente de gradient](descente-gradient.md) — la base de tous les optimiseurs
- [Rétropropagation](retropropagation.md) — fournit les gradients
- [Fonction de perte](fonction-perte.md) — ce que l'optimiseur fait baisser
- [Tensor (PyTorch)](tensor-pytorch.md) — `requires_grad`, `.grad`

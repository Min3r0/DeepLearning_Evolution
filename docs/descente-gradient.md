---
title: Descente de gradient
aliases: [Gradient descent, SGD, Descente de gradient stochastique]
tags: [concept, deep-learning, optimisation, gradient]
type: concept
créé: 2026-12-11
---

# ⛰️ Descente de gradient

> [!NOTE]
> **Définition**
> La **descente de gradient** minimise une [Fonction de perte](fonction-perte.md) $\mathcal{L}(\theta)$ en déplaçant les paramètres **à petits pas dans la direction opposée au gradient**, c'est-à-dire là où la perte descend le plus vite :
> $$\theta \leftarrow \theta - \eta\, \nabla_\theta \mathcal{L}(\theta)$$
> $\eta$ est le **taux d'apprentissage** (*learning rate*). Le gradient est fourni par la [Rétropropagation](retropropagation.md).

Index : [Deep Learning - MOC](deep-learning-moc.md) · Variantes : [Optimiseur (torch.optim)](optimiseur-torch-optim.md) · Mise en pratique : [Écosystème - Étape 3 - Apprentissage par renforcement](etape3-renforcement.md) · Alternative sans gradient : [Neuroévolution](neuroevolution.md)

## 1. L'intuition
On est dans le brouillard sur une montagne et on veut descendre dans la vallée. On ne voit pas la vallée, mais on sent la **pente sous ses pieds** (le gradient). On fait un pas vers le bas, on tâte de nouveau, et on recommence. La taille des pas est $\eta$.

Le gradient $\nabla_\theta \mathcal{L}$ est le vecteur des dérivées partielles. Il indique la direction de **plus forte montée** ; son opposé donne la plus forte descente (à l'ordre 1 : $\mathcal{L}(\theta - \eta g) \approx \mathcal{L}(\theta) - \eta \lVert g \rVert^2$).

## 2. Le taux d'apprentissage : exemple calculé

On minimise $f(w) = (w - 3)^2$ (minimum en $w = 3$), gradient $f'(w) = 2(w-3)$, départ $w_0 = 0$. Une itération donne $w \leftarrow w - 2\eta(w - 3)$, donc l'écart au minimum est multiplié par $(1 - 2\eta)$ à chaque pas.

| $\eta$ | $w_1, w_2, w_3, w_4$ | après 10 pas | Comportement |
|---|---|---|---|
| 0,1 | 0,6 · 1,08 · 1,46 · 1,77 | 2,68 | **trop petit** : convergence lente (facteur 0,8) |
| 0,5 | 3 · 3 · 3 · 3 | 3 | **idéal ici** : un seul pas (facteur 0) |
| 0,9 | 5,4 · 1,08 · 4,54 · 1,77 | 2,68 | **oscille** de part et d'autre (facteur −0,8) |
| 1,1 | 6,6 · −1,32 · 8,18 · −3,22 | −15,6 | **diverge** (facteur −1,2) |

![dg_taux_apprentissage](assets/dg_taux_apprentissage.png)

> [!TIP]
> **À retenir**
> Il existe un $\eta$ maximal au-delà duquel la descente diverge. Il dépend de la **courbure** de la perte (ici $f'' = 2$, divergence dès $\eta > 2 / f'' = 1$). Dans un réseau, la courbure varie selon les directions et au cours de l'entraînement : c'est ce que les [optimiseurs adaptatifs](optimiseur-torch-optim.md) (Adam, RMSprop) compensent.

## 3. Trois façons de calculer le gradient

| Variante | Gradient calculé sur… | Avantages | Inconvénients |
|---|---|---|---|
| **Batch** (« pleine ») | tout le jeu de données | direction exacte | une seule mise à jour par passage ; impossible sur de gros jeux |
| **Stochastique** (SGD) | un seul exemple | très rapide, bruit qui aide à sortir des mauvais minima | très bruité |
| **Mini-lot** | $B$ exemples (32 à 1 024) | bon compromis ; exploite le parallélisme (GPU, vectorisation) | $B$ à régler |

En pratique, « SGD » désigne presque toujours la version **par mini-lots**. À l'étape 3, DQN tire des mini-lots de **128** transitions dans sa mémoire de rejeu, et PPO découpe chaque collecte de 2 048 transitions en mini-lots de **512**.

> [!NOTE]
> **Données indépendantes**
> La SGD suppose des exemples **tirés indépendamment**. En renforcement, deux pas successifs sont presque identiques. DQN mélange donc ses données avec une **mémoire de rejeu**, et PPO mélange les transitions (`torch.randperm`) et collecte dans 16 mondes en parallèle.

## 4. L'algorithme

```mermaid
flowchart TD
    I["Initialiser θ (au hasard, petit)"] --> B["Tirer un mini-lot"]
    B --> F["Propagation avant → perte L"]
    F --> R["Rétropropagation → ∇L"]
    R --> U["θ ← θ − η ∇L"]
    U --> C{"Critère d'arrêt ?<br/>(époques, validation)"}
    C -- non --> B
    C -- oui --> S["Fin"]
```

## 5. Difficultés et remèdes
- **Minima locaux et points-selles** : en grande dimension, les vrais minima locaux médiocres sont rares ; les **points-selles** et les plateaux ralentissent davantage. Le bruit de la SGD et le *momentum* aident.
- **Vallées étroites** (courbures très différentes selon les directions) : la descente oscille sur la pente raide et avance lentement dans la vallée. Remèdes : *momentum*, Adam (voir la figure de [Optimiseur (torch.optim)](optimiseur-torch-optim.md)).
- **Choix de $\eta$** : on teste plusieurs ordres de grandeur ($10^{-2}$, $10^{-3}$, $10^{-4}$) et on réduit souvent $\eta$ au cours de l'entraînement (*scheduler*).
- **Gradients extrêmes** : écrêtage de la norme (`clip_grad_norm_`).

## 6. Gradient contre évolution
| | Descente de gradient | [Neuroévolution](neuroevolution.md) (étapes 1 et 2) |
|---|---|---|
| Information utilisée | la pente exacte de la perte, pour chaque poids | seulement le score de chaque individu |
| Exigence | perte **dérivable** | aucune (score quelconque) |
| Coût | 1 avant + 1 arrière par mini-lot | une évaluation complète par individu |
| Grands réseaux | efficace (millions ou milliards de poids) | devient lent quand le nombre de poids augmente |

L'étape 3 illustre l'écart : avec la même perception, la proie entraînée par gradient (PPO, 14,6 graines par épisode) dépasse les proies évoluées de l'étape 2 (8,1).

## 7. En PyTorch

```python
optimiseur = torch.optim.SGD(modele.parameters(), lr=0.1)   # descente de gradient « pure »
for x, y in chargeur:                 # mini-lots
    perte = F.mse_loss(modele(x), y)  # fonction de perte
    optimiseur.zero_grad()
    perte.backward()                  # rétropropagation
    optimiseur.step()                 # θ ← θ − η ∇L
```

## 🔗 Notions liées
- [Fonction de perte](fonction-perte.md) — ce que l'on minimise
- [Rétropropagation](retropropagation.md) — comment on obtient $\nabla \mathcal{L}$
- [Optimiseur (torch.optim)](optimiseur-torch-optim.md) — momentum, RMSprop, Adam
- [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md) § 3.6 · [Neuroévolution](neuroevolution.md)

---
title: Fonction de perte
aliases: [Loss, Fonction de coût, Perte, Loss function]
tags: [concept, deep-learning, optimisation, perte]
type: concept
créé: 2026-12-11
---

# 📉 Fonction de perte

> [!NOTE]
> **Définition**
> Une **fonction de perte** $L(\hat y, y)$ mesure, par **un seul nombre**, à quel point la prédiction $\hat y$ du réseau est éloignée de la cible $y$. L'apprentissage consiste à **minimiser** cette perte, en moyenne sur les données, en ajustant les poids par [Descente de gradient](descente-gradient.md). Les gradients nécessaires sont calculés par [Rétropropagation](retropropagation.md).

Index : [Deep Learning - MOC](deep-learning-moc.md) · Mise en pratique : [Écosystème - Étape 3 - Apprentissage par renforcement](etape3-renforcement.md) · Voir aussi : [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md) § 3.4

## 1. Rôle dans l'entraînement

```mermaid
flowchart LR
    X["Entrée x"] --> R["Réseau f_θ"]
    R --> P["Prédiction ŷ"]
    P --> L["Perte L(ŷ, y)"]
    Y["Cible y"] --> L
    L -->|"rétropropagation : ∂L/∂θ"| G["Gradient"]
    G -->|"optimiseur : θ ← θ − η ∇L"| R
```

La perte est le **seul** lien entre ce que l'on veut (bien prédire, bien jouer) et ce que l'on sait faire (dériver puis descendre). Elle doit donc :
- être **petite quand la prédiction est bonne** (souvent nulle si $\hat y = y$) ;
- être **dérivable** presque partout, sinon la [Rétropropagation](retropropagation.md) ne peut pas fournir de gradient ;
- donner des gradients **ni nuls ni explosifs** là où le réseau se trompe.

Sur un jeu de données, on minimise la **perte moyenne** (le *risque empirique*) : $\mathcal{L}(\theta) = \frac{1}{N} \sum_i L(f_\theta(x_i), y_i)$. En pratique on l'estime sur un **mini-lot**.

## 2. Pertes de régression

| Perte | Formule (erreur $e = \hat y - y$) | Gradient $\partial L / \partial \hat y$ | Usage |
|---|---|---|---|
| **MSE** (erreur quadratique moyenne) | $e^2$ | $2e$ | régression standard ; pénalise fortement les grosses erreurs |
| **MAE** (erreur absolue) | $\lvert e \rvert$ | $\text{signe}(e)$ | robuste aux valeurs aberrantes |
| **Huber** ($\delta = 1$) | $\tfrac12 e^2$ si $\lvert e\rvert < 1$, sinon $\lvert e\rvert - \tfrac12$ | $e$ borné à $[-1 ; 1]$ | **DQN** : gradient borné, robuste aux cibles bruitées |

![perte_comparaison](assets/perte_comparaison.png)

> [!NOTE]
> **Huber contre MSE**
> Pour une erreur de 0,5, Huber et $\tfrac12$MSE valent tous deux **0,125**. Pour une erreur de 3, $\tfrac12$MSE vaut **4,5** mais Huber seulement **2,5**, et surtout son gradient plafonne à 1 au lieu de 3. En DQN, les cibles $y = r + \gamma \max Q$ sont elles-mêmes des estimations bruitées : Huber évite qu'une cible aberrante ne donne un pas de gradient énorme.

## 3. Pertes de classification

| Perte | Formule | Sortie associée | Usage |
|---|---|---|---|
| **Entropie croisée binaire** (BCE) | $-[y \ln p + (1-y)\ln(1-p)]$ | sigmoïde | 2 classes |
| **Entropie croisée** (CE) | $-\ln p_{\text{classe vraie}}$ | softmax | $K$ classes |
| Charnière (*hinge*) | $\max(0,\ 1 - y\,z)$ | score brut | SVM |

> [!NOTE]
> **Exemple calculé (vérifié en Python)**
> Trois exemples, cibles $y = (1, 0, 1)$, probabilités prédites $p = (0{,}9 ;\ 0{,}2 ;\ 0{,}4)$.
> - **MSE** $= \frac{0{,}01 + 0{,}04 + 0{,}36}{3} = 0{,}137$.
> - **BCE** : termes $-\ln 0{,}9 = 0{,}105$ ; $-\ln 0{,}8 = 0{,}223$ ; $-\ln 0{,}4 = 0{,}916$ → moyenne **0,415**.
> Le 3ᵉ exemple (mal classé) pèse pour 74 % de la BCE, contre 88 % de la MSE. Mais quand $p \to 0$ pour une classe vraie, la BCE tend vers l'infini alors que la MSE reste bornée à 1 : la BCE **punit sévèrement** les erreurs commises avec assurance.
>
> **Softmax + CE** sur les logits $(2{,}0 ;\ 1{,}0 ;\ 0{,}1)$ avec la classe 0 vraie : $p = (0{,}659 ;\ 0{,}242 ;\ 0{,}099)$ (voir [Fonction d'activation](fonction-activation.md)) et $L = -\ln 0{,}659 = 0{,}417$.

> [!TIP]
> **Pourquoi l'entropie croisée plutôt que la MSE en classification ?**
> Avec une sortie sigmoïde, le gradient de la MSE contient le facteur $\sigma'(z)$, qui s'écrase quand le neurone sature ([Fonction d'activation](fonction-activation.md) § gradient évanescent). Avec la BCE, ce facteur se simplifie : $\partial L / \partial z = p - y$. Le gradient reste donc fort quand le modèle se trompe lourdement.

## 4. Pertes de l'apprentissage par renforcement

En [Apprentissage par renforcement](apprentissage-renforcement.md), il n'y a pas d'étiquette $y$ donnée d'avance : on la **fabrique** à partir des récompenses.

| Méthode | Perte | Ce qui joue le rôle de la cible |
|---|---|---|
| DQN | Huber$\big(Q(s,a) - y\big)$ | $y = r + \gamma\, Q_\text{cible}(s', a')$ (équation de Bellman), **non dérivée** (`torch.no_grad()`) |
| PPO, acteur | $-\min\big(\rho A,\ \text{clip}(\rho, 0{,}8, 1{,}2) A\big)$ | l'avantage $A$ (« mieux que prévu ? ») |
| PPO, critique | $(V(s) - \hat R)^2$ (MSE) | le retour estimé $\hat R$ |
| PPO, exploration | $-c_e\,\mathcal{H}(\pi)$ | aucune : on **récompense** l'incertitude pour continuer à explorer |

La perte totale de PPO est une **somme pondérée** de trois termes : c'est courant, et les coefficients ($c_v = 0{,}5$, $c_e = 0{,}01$) sont des hyperparamètres.

## 5. En PyTorch

```python
import torch.nn.functional as F
F.mse_loss(pred, cible)                  # MSE
F.l1_loss(pred, cible)                   # MAE
F.smooth_l1_loss(pred, cible)            # Huber (δ = 1) — utilisé par DQN à l'étape 3
F.binary_cross_entropy_with_logits(z, y) # BCE, prend les logits (plus stable que sigmoïde + BCE)
F.cross_entropy(logits, classes)         # softmax + CE en une seule opération stable
```

> [!WARNING]
> **Pièges fréquents**
> - Appliquer un softmax **puis** `F.cross_entropy` : la fonction applique déjà le softmax.
> - Laisser le gradient traverser la **cible** (en DQN, la cible doit être calculée sous `torch.no_grad()`).
> - Comparer des pertes de natures différentes : une perte plus faible ne veut pas dire un meilleur modèle si la perte a changé. En renforcement, la perte de DQN ne mesure **pas** la qualité du jeu (voir `eco3_dqn_perte.png`) : il faut regarder les récompenses.

## 🔗 Notions liées
- [Rétropropagation](retropropagation.md) — calcule $\partial L / \partial \theta$
- [Descente de gradient](descente-gradient.md) — utilise ce gradient
- [Optimiseur (torch.optim)](optimiseur-torch-optim.md) — variantes de la descente (Adam…)
- [Fonction d'activation](fonction-activation.md) — le couple sortie / perte (sigmoïde + BCE, softmax + CE)
- [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md) · [Apprentissage par renforcement](apprentissage-renforcement.md)

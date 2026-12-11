---
title: Rétropropagation
aliases: [Backpropagation, Backprop, Rétropropagation du gradient]
tags: [concept, deep-learning, optimisation, gradient, autograd]
type: concept
créé: 2026-12-11
---

# 🔁 Rétropropagation

> [!NOTE]
> **Définition**
> La **rétropropagation** (*backpropagation*) calcule **efficacement** le gradient de la [Fonction de perte](fonction-perte.md) par rapport à **tous** les poids d'un réseau, en appliquant la **règle de dérivation en chaîne** de la sortie vers l'entrée. Son coût est du même ordre qu'une propagation avant. Elle ne modifie pas les poids : c'est la [Descente de gradient](descente-gradient.md) (via un [optimiseur](optimiseur-torch-optim.md)) qui s'en charge.

Index : [Deep Learning - MOC](deep-learning-moc.md) · Formules matricielles et exemple 2 → 2 → 1 calculé à la main : [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md) § 3.5 et § 5 · Mise en pratique : [Écosystème - Étape 3 - Apprentissage par renforcement](etape3-renforcement.md)

## 1. Historique express
- 1970 : Linnainmaa décrit la **différentiation automatique en mode inverse**.
- 1986 : Rumelhart, Hinton et Williams montrent qu'elle entraîne des réseaux multicouches ([Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md)), ce qui relance les réseaux de neurones.
- Aujourd'hui : elle est automatisée par l'**autograd** des bibliothèques (PyTorch, JAX, TensorFlow).

## 2. L'idée : la règle de la chaîne sur un graphe de calcul

Tout calcul d'un réseau est une suite d'opérations élémentaires dont on connaît la dérivée locale. Si $L$ dépend de $w$ à travers $z$ puis $a$ :

$$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial a}\cdot\frac{\partial a}{\partial z}\cdot\frac{\partial z}{\partial w}$$

```mermaid
flowchart LR
    w(("w")) --> z["z = w·x + b"]
    x(("x")) --> z
    b(("b")) --> z
    z --> a["a = σ(z)"]
    a --> L["L = (a − y)²"]
    L -. "∂L/∂a = 2(a − y)" .-> a
    a -. "∂a/∂z = a(1 − a)" .-> z
    z -. "∂z/∂w = x ; ∂z/∂b = 1" .-> w
```

- **Passe avant** (flèches pleines) : on calcule et on **mémorise** les valeurs intermédiaires.
- **Passe arrière** (pointillés) : partant de $\partial L / \partial L = 1$, chaque nœud multiplie le gradient reçu par sa dérivée locale et le transmet à ses parents. Si un nœud a plusieurs enfants, les contributions **s'additionnent**.

## 3. Exemple calculé (vérifié avec `torch.autograd`)

Un neurone : $x = 2$, $w = 0{,}5$, $b = -0{,}5$, activation sigmoïde, cible $y = 1$, perte $L = (a - y)^2$.

| Étape | Calcul | Valeur |
|---|---|---|
| Avant : $z$ | $0{,}5 \times 2 - 0{,}5$ | 0,5 |
| Avant : $a$ | $\sigma(0{,}5)$ | 0,6225 |
| Avant : $L$ | $(0{,}6225 - 1)^2$ | 0,1425 |
| Arrière : $\partial L/\partial a$ | $2(a - y)$ | −0,7551 |
| Arrière : $\partial a/\partial z$ | $a(1 - a)$ | 0,2350 |
| Arrière : $\partial L/\partial z$ | produit | −0,1774 |
| $\partial L/\partial w$ | $\times\, x = 2$ | **−0,3549** |
| $\partial L/\partial b$ | $\times\, 1$ | **−0,1774** |

Les deux gradients sont négatifs : augmenter $w$ et $b$ ferait **baisser** la perte. La [Descente de gradient](descente-gradient.md) va donc les augmenter. PyTorch donne exactement ces valeurs :

```python
import torch
x = torch.tensor(2.0)
w = torch.tensor(0.5, requires_grad=True); b = torch.tensor(-0.5, requires_grad=True)
L = (torch.sigmoid(w * x + b) - 1) ** 2
L.backward()                     # rétropropagation
print(w.grad, b.grad)            # tensor(-0.3549) tensor(-0.1774)
```

## 4. Pourquoi c'est efficace
Calculer chaque dérivée partielle séparément (par différences finies) demanderait **une passe avant par poids**, soit 6 406 passes pour le réseau Q de l'étape 3. La rétropropagation obtient les 6 406 dérivées en **une passe avant et une passe arrière**, en réutilisant les produits partiels communs. C'est la **différentiation automatique en mode inverse**, idéale quand il y a beaucoup d'entrées (les poids) et une seule sortie (la perte).

## 5. Autograd en PyTorch
- Un [tenseur](tensor-pytorch.md) créé avec `requires_grad=True` (c'est le cas des poids d'un `nn.Module`) **enregistre** les opérations qui l'utilisent dans un graphe.
- `perte.backward()` parcourt ce graphe à l'envers et **accumule** les gradients dans `.grad`.
- D'où le rituel `optimiseur.zero_grad()` → `perte.backward()` → `optimiseur.step()` : sans `zero_grad`, les gradients de deux itérations s'additionneraient.
- `torch.no_grad()` et `.detach()` **coupent** le graphe. On s'en sert pour les cibles de DQN ou les valeurs collectées par PPO, qui ne doivent pas être dérivées.

```python
optimiseur.zero_grad()
perte, _ = perte_dqn(reseau, cible, lot, gamma)   # étape 3, dqn.py
perte.backward()                                  # rétropropagation
torch.nn.utils.clip_grad_norm_(reseau.parameters(), 10.0)
optimiseur.step()                                 # descente de gradient (Adam)
```

> [!WARNING]
> **Problèmes classiques**
> - **Gradient évanescent** : un produit de nombreuses dérivées < 1 (sigmoïde, tanh saturées) tend vers 0, et les premières couches n'apprennent plus (voir [Fonction d'activation](fonction-activation.md)). Remèdes : ReLU, bonne initialisation, normalisation, connexions résiduelles.
> - **Gradient explosif** : le produit devient énorme (réseaux récurrents, cibles bruitées). Remède : **écrêtage de la norme** (`clip_grad_norm_`, utilisé par DQN et PPO à l'étape 3).
> - **Fonctions non dérivables** : `argmax`, un échantillonnage, un seuil. On ne peut pas rétropropager à travers. C'est pourquoi la [Neuroévolution](neuroevolution.md) des étapes 1 et 2, qui n'utilise aucune dérivée, fonctionne même avec un environnement non dérivable. Le renforcement contourne aussi le problème : on dérive la **perte** (Bellman ou politique), jamais l'environnement.

## 🔗 Notions liées
- [Fonction de perte](fonction-perte.md) — le point de départ de la passe arrière
- [Descente de gradient](descente-gradient.md) · [Optimiseur (torch.optim)](optimiseur-torch-optim.md) — l'utilisation du gradient
- [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md) — les 4 équations matricielles de la rétropropagation
- [Tensor (PyTorch)](tensor-pytorch.md) — `requires_grad`, `.grad`, `backward()`
- [Neuroévolution](neuroevolution.md) — l'alternative sans gradient

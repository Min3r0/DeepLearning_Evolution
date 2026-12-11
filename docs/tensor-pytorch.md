---
title: Tensor (PyTorch)
aliases: [Tenseur, torch.Tensor, Tenseur PyTorch]
tags: [concept, pytorch, deep-learning, outil]
type: concept
créé: 2026-10-08
liens: ["[Deep Learning - MOC](deep-learning-moc.md)", "[Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md)", "[Rétropropagation](retropropagation.md)"]
---

# 🧊 Tensor (PyTorch)

> [!NOTE]
> **En une phrase**
> Un **tenseur** (`torch.Tensor`) est un **tableau de nombres à N dimensions** — comme un tableau NumPy — avec deux super-pouvoirs en plus : il peut **tourner sur GPU** et il peut **calculer tout seul ses gradients** (autograd). C'est *la* structure de données de PyTorch : entrées, poids, sorties, pertes… tout est tenseur.

Contexte : fiche rédigée pour comprendre la partie 1 du TP `TP_Introduction_PyTorch (2).ipynb`.

---

## 1. L'idée : une boîte de nombres rangée selon des axes

| Dimensions (`ndim`) | Nom courant | Exemple de `shape` | Exemple concret en deep learning |
|---|---|---|---|
| 0 | scalaire | `()` | la valeur de la perte |
| 1 | vecteur | `(3,)` | un exemple $\mathbf{x}=(x_1,x_2,x_3)$ |
| 2 | matrice | `(64, 3)` | un **batch** de 64 exemples à 3 variables ; une matrice de poids $W$ |
| 3 | « cube » | `(64, 28, 28)` | 64 images en niveaux de gris 28×28 |
| 4 | — | `(64, 3, 224, 224)` | 64 images couleur (canaux RVB) |

```mermaid
flowchart LR
    S["0D : 5"] --> V["1D : [5, 2, 7]"] --> M["2D : [[5,2],[1,3]]"] --> C["3D : pile de matrices"] --> N["ND : ..."]
```

> [!TIP]
> **Le réflexe à avoir**
> Avant tout calcul, **regarde la `shape`**. 80 % des erreurs PyTorch sont des incompatibilités de formes.

Chaque tenseur a 4 attributs essentiels :
- `x.shape` (ou `x.size()`) — la forme, ex. `torch.Size([2, 3, 4])`
- `x.dtype` — le type des nombres (`float32` par défaut pour les réels, `int64` pour `arange`)
- `x.device` — où il vit : `cpu` ou `cuda:0`
- `x.requires_grad` — PyTorch doit-il suivre les calculs pour en déduire des gradients ?

---

## 2. Créer un tenseur

```python
import torch
torch.manual_seed(42)              # reproductibilité

torch.zeros(2, 3, 4)               # 2 matrices de 3x4 remplies de 0
torch.ones(3)                      # [1., 1., 1.]
torch.rand(2, 3)                   # uniforme dans [0, 1]
torch.randn(3, 3)                  # loi normale N(0, 1)
torch.arange(6)                    # [0, 1, 2, 3, 4, 5]
torch.tensor([[1, 2], [3, 4]])     # depuis une liste Python
```

> [!NOTE]
> **`torch.Tensor([...])` vs `torch.tensor([...])`**
> `torch.Tensor` (majuscule) est la **classe** : appelée sur une liste, elle convertit toujours en `float32`. `torch.tensor` (minuscule) est une **fonction** qui devine le type (`int64` pour des entiers). La doc recommande `torch.tensor`.

---

## 3. Ce que le tenseur sait faire (comme NumPy)

### 3.1 Passerelle NumPy ↔ PyTorch
```python
import numpy as np
a = np.array([[1, 2], [3, 4]])
t = torch.from_numpy(a)   # NumPy -> tenseur (partage la même mémoire !)
b = t.numpy()             # tenseur CPU -> NumPy
```

### 3.2 Opérations élément par élément et in-place
```python
y = x1 + x2      # nouveau tenseur
x2.add_(x1)      # suffixe "_" = modifie x2 directement (in-place)
```

### 3.3 Changer la forme sans changer les données
```python
x = torch.arange(6)        # [0 1 2 3 4 5]          shape (6,)
x = x.view(2, 3)           # [[0 1 2], [3 4 5]]     shape (2, 3)
x.permute(1, 0)            # [[0 3], [1 4], [2 5]]  shape (3, 2)  (échange des axes)
```

### 3.4 Produit matriciel — le cœur d'une couche de neurones
Une couche [dense](perceptron-multicouche-mlp.md) calcule $H = XW$ : c'est exactement `X @ W`.

```python
x = torch.arange(6).view(2, 3)   # [[0,1,2],[3,4,5]]
W = torch.arange(9).view(3, 3)   # [[0,1,2],[3,4,5],[6,7,8]]
x @ W
# [[15, 18, 21],
#  [42, 54, 66]]
```
Vérification de la case (0,0) : $0\cdot0 + 1\cdot3 + 2\cdot6 = 15$.

### 3.5 Indexation (identique à NumPy)
```python
x = torch.arange(12).view(3, 4)
x[:, 1]     # 2e colonne
x[0]        # 1re ligne
x[:2, -1]   # 2 premières lignes, dernière colonne
x[1:]       # 2 dernières lignes
```

---

## 4. Ce que NumPy ne sait pas faire

### 4.1 Super-pouvoir n°1 : autograd (calcul automatique des gradients)

Si `requires_grad=True`, PyTorch **enregistre chaque opération** dans un *graphe de calcul*. Un appel à `.backward()` parcourt ce graphe à l'envers et applique la règle de la chaîne : c'est la [Rétropropagation](retropropagation.md) faite automatiquement.

```mermaid
flowchart LR
    x["x (requires_grad)"] -->|"+2"| a --> |"²"| b --> |"+3"| c --> |"mean"| y
    y -. "y.backward()" .-> x
```

Exemple (question 1.9 du TP), avec $\mathbf{x} = [0,1,2]$ et $y = \frac{1}{3}\sum_i\big[(x_i+2)^2+3\big]$ :

```python
x = torch.arange(3, dtype=torch.float32, requires_grad=True)
a = x + 2; b = a ** 2; c = b + 3; y = c.mean()
y.backward()
x.grad   # tensor([1.3333, 2.0000, 2.6667])
```

Vérification par la règle de la chaîne :
$$\frac{\partial y}{\partial x_i} = \underbrace{\tfrac{1}{3}}_{\text{mean}}\cdot\underbrace{1}_{c=b+3}\cdot\underbrace{2a_i}_{b=a^2}\cdot\underbrace{1}_{a=x+2} = \frac{2(x_i+2)}{3} \;\Rightarrow\; \left[\tfrac{4}{3},\ 2,\ \tfrac{8}{3}\right]$$

> [!IMPORTANT]
> **Pourquoi c'est central**
> Entraîner un réseau = ajuster les poids dans le sens opposé au gradient de la perte ([Descente de gradient](descente-gradient.md)). Sans autograd, il faudrait dériver à la main chaque couche comme dans la fiche [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md). Avec les tenseurs, `loss.backward()` remplit `.grad` de **tous** les poids.

### 4.2 Super-pouvoir n°2 : le GPU
```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x = torch.zeros(2, 3).to(device)   # le tenseur est copié sur la carte graphique
```
Un GPU fait des milliers de multiplications en parallèle → un produit 5000×5000 y est typiquement des dizaines de fois plus rapide. ⚠️ Deux tenseurs doivent être **sur le même device** pour être combinés.

---

## 5. Récapitulatif

| | Liste Python | Tableau NumPy | **Tenseur PyTorch** |
|---|---|---|---|
| N dimensions, calcul vectorisé | ❌ | ✅ | ✅ |
| Calcul sur GPU | ❌ | ❌ | ✅ |
| Gradients automatiques | ❌ | ❌ | ✅ |

> [!NOTE]
> **Analogie**
> Un tenseur, c'est un tableau NumPy qui **se souvient de comment il a été calculé** (pour pouvoir dériver) et qui **peut déménager sur le GPU** (pour aller vite).

## Pièges fréquents
- Mélanger `int64` et `float32` → utiliser `dtype=torch.float32` pour ce qui doit être dérivé.
- `.numpy()` échoue sur un tenseur GPU ou qui exige un gradient → `x.detach().cpu().numpy()`.
- Les gradients **s'accumulent** dans `.grad` : en entraînement on remet à zéro à chaque itération (`optimizer.zero_grad()`).
- `.view()` exige une mémoire contiguë ; après un `permute`, utiliser `.reshape()` ou `.contiguous().view()`.

## Liens
- Utilisé par : [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md), [Rétropropagation](retropropagation.md), [Descente de gradient](descente-gradient.md)
- Doc officielle : https://pytorch.org/docs/stable/tensors.html

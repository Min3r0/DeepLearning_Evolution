---
title: CNN
aliases: [Réseau convolutif, Réseau de neurones convolutif, Convolution, ConvNet, CNN (réseau convolutif)]
tags: [concept, deep-learning, cnn, convolution, vision, pytorch]
type: concept
créé: 2026-12-11
modifié: 2026-12-11
statut: complet
---

# 🧩 CNN — réseau de neurones convolutif

> [!NOTE]
> **En une phrase**
> Un **CNN** remplace les couches entièrement connectées d'un [MLP](perceptron-multicouche-mlp.md) par des **convolutions** : un petit **filtre** (quelques poids) glisse sur toute l'image et calcule partout le même produit scalaire. Grâce au **partage des poids** et à la **localité**, le réseau reconnaît un motif où qu'il soit dans l'image, avec beaucoup moins de poids qu'un MLP.

**Index :** [Deep Learning - MOC](deep-learning-moc.md) · **Prérequis :** [Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md), [Fonction d'activation](fonction-activation.md), [Rétropropagation](retropropagation.md), [Tensor (PyTorch)](tensor-pytorch.md) · **Mis en pratique :** [Écosystème - Étape 4 - Vision par pixels](etape4-vision.md)

---

## 1. Pourquoi pas un MLP sur les pixels ?

Une image de 32 × 32 pixels à 3 canaux contient **3 072 nombres**. Un MLP la traite comme un vecteur quelconque :
- chaque neurone de la première couche a **un poids par pixel** : avec 64 neurones, c'est déjà 196 672 poids ;
- il ignore la **géométrie** : deux pixels voisins ne sont pas plus liés que deux pixels éloignés ;
- il doit apprendre « une graine » **séparément pour chaque position** : une graine en haut à gauche et une graine en bas à droite activent des poids entièrement différents.

Les images ont pourtant deux propriétés que l'on peut exploiter :
1. **Localité** : l'information utile (un bord, un point, une tache) tient dans un petit voisinage.
2. **Invariance par translation** : un objet reste le même objet s'il se déplace.

Le CNN intègre ces deux propriétés dans son architecture. C'est un **biais inductif** : une hypothèse sur les données, posée avant l'apprentissage, qui réduit ce qu'il reste à apprendre.

---

## 2. La convolution

### 2.1 Définition
Un filtre (ou **noyau**) $K$ de taille $k \times k$ glisse sur l'image $X$. À chaque position $(i, j)$, on calcule la somme des produits terme à terme, plus un biais :

$$Y_{i,j} = b + \sum_{c}\sum_{u=0}^{k-1}\sum_{v=0}^{k-1} K_{c,u,v}\; X_{c,\ s\,i+u,\ s\,j+v}$$

- $c$ parcourt les **canaux d'entrée** (3 pour une image couleur) : un filtre a donc $C_\text{in} \times k \times k$ poids ;
- $s$ est le **pas** (*stride*) : de combien de pixels on décale le filtre ;
- la sortie $Y$ est une **carte d'activation** (*feature map*) ; une couche a $C_\text{out}$ filtres, donc $C_\text{out}$ cartes.

On applique ensuite une [Fonction d'activation](fonction-activation.md) (ReLU en général), exactement comme dans un MLP.

> [!NOTE]
> **Convolution ou corrélation ?**
> En mathématiques, la convolution retourne le noyau avant de le faire glisser. Les bibliothèques de deep learning (`torch.nn.Conv2d`) calculent en réalité une **corrélation croisée**, sans retournement. Comme le noyau est **appris**, la différence n'a aucune importance pratique.

### 2.2 Taille de sortie
Pour une entrée $n \times n$, un noyau $k$, un pas $s$ et un remplissage (*padding*) $p$ :

$$n_\text{sortie} = \left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1$$

Exemple de l'étape 4 (sans remplissage) : $32 \xrightarrow{k=4,\ s=2} 15 \xrightarrow{k=3,\ s=2} 7 \xrightarrow{k=3,\ s=1} 5$.

### 2.3 Exemple calculé à la main
Image 5 × 5 contenant une « croix », filtre 3 × 3 « détecteur de croix » :

```text
X =  0 0 0 0 0        K =  0 1 0          Y = K ⋆ X (pas 1) =  2 2 2
     0 0 1 0 0             1 1 1                               2 5 2
     0 1 1 1 0             0 1 0                               2 2 2
     0 0 1 0 0
     0 0 0 0 0
```
- Au centre, le filtre recouvre exactement la croix : $1+1+1+1+1 = 5$, la réponse **maximale**.
- Partout ailleurs, il n'en recouvre que 2 pixels : 2.
- **Avec un pas de 2**, on ne calcule que les positions (0,0), (0,2), (2,0) et (2,2) : la sortie vaut `[[2, 2], [2, 2]]` et **le 5 a disparu**. Un pas trop grand peut faire rater un petit objet ; c'est pourquoi la première couche de l'étape 4 a un filtre (4) plus grand que son pas (2).
- Un filtre « bord vertical » $\begin{pmatrix}-1&0&1\\-1&0&1\\-1&0&1\end{pmatrix}$ donne `[[2, 0, -2], [3, 0, -3], [2, 0, -2]]` : positif sur le bord gauche de la croix, négatif sur le bord droit.

*Calculs vérifiés avec `torch.nn.functional.conv2d`.*

### 2.4 Équivariance par translation
Décaler l'image décale la carte d'activation **de la même quantité**, sans la changer : si la croix se déplace d'un pixel vers la droite, le 5 se déplace d'un pixel vers la droite (`[[0, 2, 2], [1, 2, 5], [0, 2, 2]]`, aux bords près). C'est la traduction mathématique du partage des poids. Le test `test_convolution_equivariante_par_translation` de l'étape 4 le vérifie sur le vrai réseau.

---

## 3. Architecture d'un CNN

```mermaid
flowchart LR
    I["Image<br/>3 × 32 × 32"] --> C1["Conv 4×4, pas 2<br/>16 filtres + ReLU<br/>16 × 15 × 15"]
    C1 --> C2["Conv 3×3, pas 2<br/>32 filtres + ReLU<br/>32 × 7 × 7"]
    C2 --> C3["Conv 3×3, pas 1<br/>32 filtres + ReLU<br/>32 × 5 × 5"]
    C3 --> F["Aplatir<br/>800"]
    F --> D["Dense 128<br/>(+ énergie)"]
    D --> S["Sorties<br/>(classes, actions…)"]
```

- **Hiérarchie de caractéristiques** : la 1re couche détecte des motifs simples (un point, un bord), les suivantes combinent ces motifs en formes plus grandes et plus abstraites.
- **Champ récepteur** : la zone de l'image qui influence un neurone grandit à chaque couche. À l'étape 4, un neurone de la 3e couche voit $4 + (3-1)\cdot 2 + (3-1)\cdot 4 = 16$ pixels de côté, soit la moitié de l'image.
- **Sous-échantillonnage** : un pas > 1 ou une couche de *pooling* (max sur des blocs 2 × 2) réduit la taille des cartes et rend le réseau un peu **invariant** aux petits décalages.
- **Tête dense** : à la fin, on aplatit les cartes et on termine par un MLP. Les cartes gardent la **position** des motifs : le réseau sait qu'une graine est « devant à gauche ».

### 3.1 Nombre de poids (étape 4)
| Couche | Calcul | Poids |
|---|---|---|
| Conv 1 | 16 × (3 × 4 × 4) + 16 | 784 |
| Conv 2 | 32 × (16 × 3 × 3) + 32 | 4 640 |
| Conv 3 | 32 × (32 × 3 × 3) + 32 | 9 248 |
| Dense | 128 × (800 + 1) + 128 | 102 656 |
| Acteur + critique | 6 × 129 + 1 × 129 | 903 |
| **Total** | | **118 231** |

Le témoin MLP sur les mêmes pixels (3 073 → 64 → 64 → 6, et un critique identique) a **402 247** poids, soit 3,4 fois plus. Les trois convolutions ne comptent que 14 672 poids : l'essentiel est dans la couche dense.

---

## 4. En PyTorch

```python
import torch
from torch import nn

encodeur = nn.Sequential(
    nn.Conv2d(3, 16, kernel_size=4, stride=2), nn.ReLU(),   # 3×32×32 -> 16×15×15
    nn.Conv2d(16, 32, kernel_size=3, stride=2), nn.ReLU(),  #         -> 32×7×7
    nn.Conv2d(32, 32, kernel_size=3, stride=1), nn.ReLU(),  #         -> 32×5×5
    nn.Flatten(),                                           #         -> 800
)
x = torch.rand(8, 3, 32, 32)       # un lot de 8 images (lot, canaux, hauteur, largeur)
print(encodeur(x).shape)           # torch.Size([8, 800])
```
Les tenseurs d'images sont rangés au format **NCHW** (lot, canaux, hauteur, largeur) : voir [Tensor (PyTorch)](tensor-pytorch.md). Les gradients des filtres sont calculés par la [Rétropropagation](retropropagation.md) comme pour toute autre couche (`perte.backward()`).

---

## 5. Repères historiques
| Année | Étape |
|---|---|
| 1959–1962 | Hubel et Wiesel : les neurones du cortex visuel du chat répondent à des **bords orientés** dans une petite zone du champ visuel |
| 1980 | Fukushima, *Neocognitron* : couches de détecteurs locaux et de sous-échantillonnage, sans gradient |
| 1989–1998 | LeCun, **LeNet** : convolutions entraînées par rétropropagation, lecture des chèques |
| 2012 | Krizhevsky, Sutskever, Hinton, **AlexNet** : ImageNet, GPU, ReLU, dropout ; début du deep learning moderne |
| 2013–2015 | DeepMind, **DQN sur Atari** : un CNN apprend à jouer à partir des pixels, par [Apprentissage par renforcement](apprentissage-renforcement.md) |
| 2015 | He et al., **ResNet** : connexions résiduelles, plus de 100 couches |

---

## 6. Ce qu'on a observé à l'étape 4
Voir [Écosystème - Étape 4 - Vision par pixels](etape4-vision.md) pour les chiffres :
- les **filtres appris** de la 1re couche (`eco4_filtres.png`) ;
- une **carte de saillance** (gradient de la décision par rapport aux pixels) qui montre **où regarde** le réseau ;
- la comparaison CNN / MLP sur les mêmes pixels, et pixels / capteurs conçus à la main.

---

## 7. À retenir
- Convolution = **petit filtre partagé** qui glisse sur l'image → localité + équivariance par translation + peu de poids.
- Taille de sortie : $\lfloor (n + 2p - k)/s \rfloor + 1$.
- Un CNN = convolutions + ReLU (+ pooling) qui extraient des caractéristiques, puis une tête dense qui décide.
- Les filtres ne sont pas programmés : ils sont **appris** par descente de gradient, comme les poids d'un MLP.

## Liens
[Perceptron multicouche (MLP)](perceptron-multicouche-mlp.md) · [Fonction d'activation](fonction-activation.md) · [Rétropropagation](retropropagation.md) · [Descente de gradient](descente-gradient.md) · [Tensor (PyTorch)](tensor-pytorch.md) · [Apprentissage par renforcement](apprentissage-renforcement.md) · [Écosystème - Étape 4 - Vision par pixels](etape4-vision.md) · [Deep Learning - MOC](deep-learning-moc.md)
